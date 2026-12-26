"""Score several completions with the same prefix per example. Separate causal attention for every option."""
from choicedata import *
from llama import Llama,t,F
def batches(rows,budget=1800):
    # Compute roots and tails in separate attention calls to keep the quadratic part causal.
    pending=[];p=0;z=0
    for e in sorted(rows,key=lambda a:(len(a.inputs),a.cost,a.idx,a.variant)):
        ntail=e.cost-len(e.inputs)
        if pending and (len(pending)+1)*(max(p,len(e.inputs))+max(z,ntail))>budget:
            yield pending
            pending=[];p=z=0
        pending.append(e)
        p=max(p,len(e.inputs));z=max(z,ntail)
    if pending:yield pending
class Paths:
    def __init__(self,rows,dev):
        self.rows=rows
        self.P=P=max(len(r.inputs) for r in rows)
        self.T=T=max(e.cost-len(e.inputs) for e in rows)
        self.N=N=len(rows);self.C=C=len(rows[0].targets)
        full=np.zeros((N,P+T),dtype=np.int64)
        bias=np.zeros((N,1,T,P+T),dtype=bool)
        pos=np.zeros((N,1,T),dtype=np.int64)
        idx=[];output=[];labels=[];ptr=[]
        for i,row in enumerate(rows):
            assert len(row.targets)==C
            v=len(row.inputs)
            assert v
            full[i,:v]=row.inputs
            root=len(idx);idx.append(i*(P+T)+v-1)
            cur=0
            bias[i,:,:,:v]=True
            for j,seq in enumerate(row.targets):
                after=len(seq)-1
                assert len(seq)>=row.length[j]>=1
                ptr.append(len(output))
                output.append(root);labels.append(seq[0])
                for a,(x,y) in enumerate(zip(seq,seq[1:])):
                    full[i,P+cur+a]=x
                    pos[i,0,cur+a]=v+a
                    bias[i,0,cur+a,P+cur:P+cur+a+1]=True
                    idx.append(i*(P+T)+P+cur+a)
                    output.append(len(idx)-1)
                    labels.append(y)
                cur+=after
            assert cur<=T
        tensors=lambda *args:tuple(t.as_tensor(np.asarray(x),device=dev) for x in args)
        self.full,self.bias,self.pos,self.idx,self.output,self.labels=tensors(full,bias,pos,idx,output,labels)
        self.ptr=np.array(ptr)
        self.chosen=np.array([i*C+r.answer for i,r in enumerate(rows)])
        self.length=np.array([k for r in rows for k in r.length])
        self.ends=self.ptr+self.length
        self.width=len(idx)
        assert np.all(self.ends<=np.r_[self.ptr[1:],len(output)])
    def attention(self,m,q,k,v):
        b,p,d=self.N,self.P,m.d
        z=self.T
        def rot(x):
            x=x.view(b,p+z,-1,d).transpose(1,2)
            a,c=x.chunk(2,-1)
            def rotate(u,v,co,si):return t.cat([u*co-v*si,u*si+v*co],-1)
            one=rotate(a[:,:,:p],c[:,:,:p],m.cs[:p],m.sn[:p])
            if not z:return one
            two=rotate(a[:,:,p:],c[:,:,p:],self.co,self.si)
            return t.cat([one,two],2)
        q,k=rot(q),rot(k)
        v=v.view(b,p+z,-1,d).transpose(1,2)
        factor=q.shape[1]//k.shape[1]
        k=k.repeat_interleave(factor,1);v=v.repeat_interleave(factor,1)
        h=F.scaled_dot_product_attention(q[:,:,:p],k[:,:,:p],v[:,:,:p],is_causal=True)
        if z:
            tail=F.scaled_dot_product_attention(q[:,:,p:],k,v,attn_mask=self.bias)
            h=t.cat((h,tail),2)
        return h.transpose(1,2).reshape(b,p+z,-1)
    def forward(self,m,kend,lead=0,steps=None):
        self.co=m.cs[self.pos];self.si=m.sn[self.pos]
        h=m.enter(self.full)[0]
        if lead:
            x=h[:,:1]
            for j in range(lead):x=m.step(x,None,j)
            h=t.cat((x,h[:,1:]),1)
        for k in range(1,kend+1):
            for j in range(m.core):
                stem='model.layers.layers.'+str(j)+'.'
                y=m.norm(h,stem+'input_layernorm')
                q,k0,v=[m.linear(y,stem+'self_attn.'+p+'_proj') for p in 'qkv']
                h=h+m.linear(self.attention(m,q,k0,v),stem+'self_attn.o_proj').float()
                y=m.norm(h,stem+'post_attention_layernorm')
                u=F.silu(m.linear(y,stem+'mlp.gate_proj'))*m.linear(y,stem+'mlp.up_proj')
                h=h+m.linear(u,stem+'mlp.down_proj').float()
            if steps is None or k in steps:
                yield k,h.flatten(0,1).index_select(0,self.idx)
    def score(self,m,h,chunk=128):
        # No option, label or target length enters the unembedding.
        nll=[];hit=[];first=[]
        x=m.exit(h)
        for start in range(0,len(x),chunk):
            l=m.unembed(x[start:start+chunk]).log_softmax(-1)
            j=(self.output>=start)&(self.output<start+l.size(0))
            where=t.nonzero(j).squeeze(1)
            sample=self.output.index_select(0,where)-start
            target=self.labels.index_select(0,where)
            predicted=l.argmax(-1).index_select(0,sample)
            nll.append(t.stack([where.float(),-l[sample,target],(target==predicted).float(),predicted.float()],1))
        ans=t.cat(nll).cpu().numpy()
        a=ans[np.argsort(ans[:,0])]
        assert np.array_equal(a[:,0],np.arange(len(self.output))) and np.isfinite(a).all()
        def scatter(z):
            v=np.r_[0.,z.astype(float).cumsum()]
            return v[self.ends]-v[self.ptr]
        loss=scatter(a[:,1]);greedy=scatter(a[:,2])==self.length
        phrase=np.add.reduceat(a[:,1].astype(float),self.ptr)
        id0=a[self.ptr,3].reshape(self.N,self.C)
        assert np.all(id0==id0[:,:1]) and (phrase+1e-5>=loss).all()
        return np.stack((loss,phrase,greedy,a[self.ptr,1],a[self.ptr,2]),axis=-1).reshape(self.N,self.C,5)
