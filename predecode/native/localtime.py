"""Variable loop budgets for segments or single queries with a read-only virtual KV slot."""
from llama import *
from dataclasses import dataclass
def rotary(z,m,pos):
    c,s=m.cs[pos:pos+z.shape[2]],m.sn[pos:pos+z.shape[2]]
    a,b=z.chunk(2,-1)
    return t.cat([a*c-b*s,b*c+a*s],-1)
def qkv(m,x,j,pos):
    s=f'model.layers.layers.{j}.'
    y=m.norm(x,s+'input_layernorm')
    def item(name):
        return m.linear(y,s+'self_attn.'+name+'_proj').view(len(x),x.shape[1],-1,m.d).transpose(1,2)
    return rotary(item('q'),m,pos),rotary(item('k'),m,pos),item('v')
def complete(m,x,j,heads):
    s=f'model.layers.layers.{j}.'
    delta=heads.transpose(1,2).reshape(len(x),x.shape[1],-1)
    h=x+m.linear(delta,s+'self_attn.o_proj').float()
    y=m.norm(h,s+'post_attention_layernorm')
    u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
    return h+m.linear(u,s+'mlp.down_proj').float()
@dataclass
class Slice:
    depth:int
    count:int
    cells:list
    def read(self,t0,maximum,idx,rule):
        if rule=='kv':key='repeat';value='end'
        elif rule=='vk':key='end';value='repeat'
        else:key=value=rule
        a=self.cells[choose(t0,maximum,self.depth,key)][idx][0]
        b=self.cells[choose(t0,maximum,self.depth,value)][idx][1]
        return a,b
def choose(i,k,previous,how):
    if how=='repeat':val=i
    elif how=='end':val=i+previous-k
    elif how=='phase':val=int((i+.5)*previous/k)
    elif how=='last':val=previous-1
    elif how=='rescale':val=round(i*(previous-1)/max(1,k-1))
    else:raise KeyError(how)
    return min(previous-1,max(0,val))
def sender(m,x,average=False):
    """Precompute exactly the first row of the Transformer once, omitting unused query projection."""
    assert x.ndim==2
    h=x[:,None,:].float()
    vlist=[];states=[h]
    for i in range(m.L):
        rows=[]
        for j in range(m.core):
            s=f'model.layers.layers.{j}.'
            y=m.norm(h,s+'input_layernorm')
            def one(w):
                return m.linear(y,s+'self_attn.'+w+'_proj').view(len(h),-1,1,m.d)
            k,v=one('k'),one('v')
            if average:rows.append((k.double().mean(0,keepdim=True).float(),v.double().mean(0,keepdim=True).float()))
            else:rows.append((k,v))
            h=complete(m,h,j,v.repeat_interleave(m.D//v.shape[1]//m.d,dim=1))
        vlist.append(rows);states.append(h)
    return vlist,t.cat(states,dim=1)
def slot_sources(m,clock,k,show=0):
    """Clock IDs are not updated in the main network, and depend only on the current budget."""
    if clock is None:return [None for _ in range(k)]
    if show in ('off','natural'):show=m.L
    if show in ('active',0):show=k
    assert isinstance(show,int) and 1<=show<=m.L
    return [clock[min(m.L-1,max(0,m.L-show+i))] for i in range(k)]
class LocalTime:
    """Reference implementation for arbitrary depths. No cache allocation for inactive layer-token pairs."""
    def __init__(self,m,clock=None,rule='repeat',basepos=None):
        self.m=m;self.clock=clock;self.history=[];self.rule=rule
        self.basepos=int(clock is not None) if basepos is None else basepos
        self.width=0;self.tokens=0
        assert self.basepos in (0,1) and (clock is None or self.basepos==1)
    def clone(self):
        new=LocalTime(self.m,self.clock,self.rule,self.basepos)
        new.history=self.history.copy();new.width=self.width;new.tokens=self.tokens
        return new
    def consume(self,ids,k,show='active',rule=None,keep=True):
        m=self.m;B,N=ids.shape
        assert 1<=k<=m.L and N>0 and ids.ndim==2
        slot=slot_sources(m,self.clock,k,show);rule=rule or self.rule
        pos=self.basepos+self.width;prefix=self.width+int(self.clock is not None)
        assert pos+N<=len(m.cs)
        mask=None
        if prefix and N>1:
            mask=t.arange(prefix+N,device=ids.device)[None,:]<=t.arange(prefix,prefix+N,device=ids.device)[:,None]
        h=m.E[ids].float()
        cache=[]
        for i in range(k):
            plane=[]
            for j in range(m.core):
                q,a,b=qkv(m,h,j,pos)
                if keep:plane.append((a,b))
                pairs=[]
                if slot[i] is not None:
                    pairs.append(tuple(s.expand(B,-1,-1,-1) for s in slot[i][j]))
                for past in self.history:pairs.append(past.read(i,k,j,rule))
                if pairs:
                    pairs.append((a,b))
                    a,b=[t.cat(blocks,dim=2) for blocks in zip(*pairs)]
                r=q.shape[1]//a.shape[1]
                attn=F.scaled_dot_product_attention(q,a.repeat_interleave(r,1),b.repeat_interleave(r,1),
                        attn_mask=mask,is_causal=(not prefix and N>1))
                h=complete(m,h,j,attn)
            if keep:cache.append(plane)
        if keep:
            self.history.append(Slice(k,N,cache))
            self.tokens+=k*N
            self.width+=N
        return h
    def entries(self):
        return sum(c.depth*c.count for c in self.history)
    def size(self):
        return sum(v.numel()*v.element_size() for group in self.history for layers in group.cells for pair in layers for v in pair)
def build_slots(m,idx=17,full=False):
    h=m.E[t.as_tensor([idx],device=m.dev)]
    one,path=sender(m,h)
    res={'foreign':one}
    if full:
        from codebook import pool
        emb=m.E[t.as_tensor(pool()[0],device=m.dev)]
        av,st=sender(m,emb,True)
        res.update(mean=av,startmean=sender(m,emb.mean(0,keepdim=True))[0])
    return res
