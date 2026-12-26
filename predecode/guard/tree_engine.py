"""Causal multi-branch verification for Qwen2.5. Weights and prefill use guard.engine.Engine.

The input includes the most recent committed token (row 0), tree nodes and
possibly inert padding. Every row sees the prefix, its ancestors and itself.
Each row's position is its depth plus the number of already cached tokens.
"""
from guard.engine import Engine,F,t,np

class Layout:
    def __init__(self,last,tree,start,minimum=1):
        parent=[-1];depth=[0];words=[last];lookup=[{}]
        def add(i,tb):
            for token,sub in tb.items():
                j=len(parent);lookup[i][token]=j
                parent.append(i);depth.append(depth[i]+1);words.append(token)
                lookup.append({})
                add(j,sub)
        add(0,tree)
        self.n=len(parent);self.rows=n=max(minimum,self.n)
        self.parent,self.depth,self.words,self.lookup=parent,depth,words,lookup
        self.front=start
        # A single small host-to-device copy. Last column carries the physical base offset.
        a=np.zeros((n,n+3),dtype=np.int64)
        a[0,-1]=start
        a[:self.n,0]=words
        a[:self.n,1]=depth
        a[0,2]=1
        for j in range(1,n):
            a[j,2:-1]=a[parent[j] if j<self.n else 0,2:-1]
            a[j,2+j]=1
        self.inputs=t.from_numpy(a)
    def finish(self,outputs,left,eos):
        p=0;take=[];accepted=[]
        while True:
            take.append(p);w=outputs[p];accepted.append(w)
            if w in eos or len(take)==left or w not in self.lookup[p]:break
            p=self.lookup[p][w]
        return accepted,take

class TreeEngine(Engine):
    def multi(self,z):
        n=z.size(0);start=z[0,-1]
        physical=start+self.index[:n]
        logical=start+z[:,1]
        co=self.cos.index_select(0,logical);si=self.sin.index_select(0,logical)
        x=self.E.index_select(0,z[:,0])
        visible=(self.index<start).expand(n,-1).clone()
        visible.index_copy_(1,physical,z[:,2:-1].bool())
        def rope(a):
            p,q=a.chunk(2,-1)
            return a*co+t.cat((-q,p),-1)*si
        for i,(na,qkv,qkvb,o,nm,gu,dn) in enumerate(self.layers):
            q,k,v=F.linear(self.norm(x,na),qkv,qkvb).split(self.sizes,-1)
            q=rope(q.view(n,self.h,self.d).transpose(0,1))
            k=rope(k.view(n,self.k,self.d).transpose(0,1))
            v=v.view(n,self.k,self.d).transpose(0,1)
            ck,cv=self.cache[i].unbind(0)
            ck.index_copy_(1,physical,k);cv.index_copy_(1,physical,v)
            h=self.h//self.k
            att=F.scaled_dot_product_attention(q[None],ck.repeat_interleave(h,0)[None],
                    cv.repeat_interleave(h,0)[None],attn_mask=visible,is_causal=False)
            x=x+F.linear(att[0].transpose(0,1).reshape(n,self.width),o)
            g,u=F.linear(self.norm(x,nm),gu).chunk(2,-1)
            x=x+F.linear(F.silu(g)*u,dn)
        return F.linear(self.norm(x,self.N),self.U).float()
    def compact(self,start,take):
        # The bonus or correction token is the *next* root. Do not copy its KV.
        if take[-1]+1!=len(take):
            ix=t.tensor([start+j for j in take],device=self.device,dtype=t.long)
            selected=self.cache.index_select(3,ix)
            self.cache[:,:,:,start:start+len(take)].copy_(selected)
    def capture(self,sizes):
        """One CUDA graph per measured shape. Can fall back to eager for unusual widths."""
        self.graphs={}
        if not str(self.device).startswith('cuda'):return
        for n in sorted(set(sizes)):
            z=Layout(1,{},0,n).inputs.to(self.device)
            s=t.cuda.Stream()
            s.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(s):
                for _ in range(4):self.multi(z).argmax(-1)
            t.cuda.current_stream().wait_stream(s);t.cuda.synchronize()
            g=t.cuda.CUDAGraph()
            with t.cuda.graph(g):
                values=self.multi(z).argmax(-1)
            self.graphs[n]=(g,z,values)
        t.cuda.synchronize()
    def step(self,layout,left):
        assert layout.front>=0 and layout.front+layout.rows<=self.cap and left>0
        if layout.rows in getattr(self,'graphs',{}):
            g,z,values=self.graphs[layout.rows]
            z.copy_(layout.inputs)
            g.replay()
        else:
            values=self.multi(layout.inputs.to(self.device)).argmax(-1)
        output=values.tolist()
        accepted,take=layout.finish(output,left,self.eos)
        self.compact(layout.front,take)
        return accepted
