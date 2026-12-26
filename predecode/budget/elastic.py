"""Causal multi-rate inference with an unmodified decoder. Two implementations share only block algebra."""
from fractions import Fraction
from dataclasses import dataclass
import torch as t
import torch.nn.functional as F
import math
class AD:
    def __init__(self,m,L=6):
        self.m=m;self.dev=m.embedding.weight.device;self.L=L
        self.depth=len(m.blocks);self.d=m.cfg.width//m.cfg.heads;self.kv=m.cfg.heads
        self.heads=m.cfg.heads
    def begin(self,u):return self.m.enter(u)
    def logits(self,x):return self.m.read(x)
    def project(self,h,b,pos):
        m=self.m;z=m.blocks[b]
        u=z.qkv(z.ln1(h))
        q,k,v=u.view(*h.shape[:2],3,self.heads,self.d).transpose(1,3).unbind(2)
        c=m.cos.index_select(0,pos);s=m.sin.index_select(0,pos)
        def rotate(x):
            f,g=x.chunk(2,-1)
            return t.cat([c*f-s*g,c*g+s*f],-1)
        return rotate(q),rotate(k),v
    def finish(self,h,b,value):
        z=self.m.blocks[b]
        h=h+z.proj(value.transpose(1,2).reshape_as(h))
        g,v=z.up(z.ln2(h)).chunk(2,-1)
        return h+z.down(F.silu(g)*v)
class Mu:
    def __init__(self,m):
        self.m=m;self.dev=m.dev;self.L=m.L;self.d=m.d
        self.kv=m.w['model.layers.layers.0.self_attn.k_proj.weight'].shape[0]//m.d
        self.heads=m.D//self.d;self.depth=m.core
        assert m.lead==m.tail==0
    def begin(self,u):return self.m.E[u].float()
    def logits(self,x):return self.m.unembed(self.m.exit(x))
    def project(self,h,b,pos):
        m=self.m
        key='model.layers.layers.'+str(b)+'.'
        x=m.norm(h,key+'input_layernorm')
        q,k,v=(m.linear(x,key+'self_attn.'+z+'_proj').view(*h.shape[:2],-1,self.d).transpose(1,2) for z in 'qkv')
        c=m.cs.index_select(0,pos);s=m.sn.index_select(0,pos)
        def turn(x):
            f,g=x.chunk(2,-1)
            return t.cat([c*f-s*g,c*g+s*f],-1)
        return turn(q),turn(k),v
    def finish(self,h,b,value):
        m=self.m;key='model.layers.layers.'+str(b)+'.'
        h=h+m.linear(value.transpose(1,2).reshape_as(h),key+'self_attn.o_proj')
        x=m.norm(h,key+'post_attention_layernorm')
        return h+m.linear(F.silu(m.linear(x,key+'mlp.gate_proj'))*m.linear(x,key+'mlp.up_proj'),key+'mlp.down_proj')
def attend(q,k,v,mask=None,causal=False):
    ratio=q.shape[1]//k.shape[1]
    if ratio>1:k=k.repeat_interleave(ratio,1);v=v.repeat_interleave(ratio,1)
    return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=causal)
def multiplier(k,L):return (k-1)/(L-1)
def timeline(levels,rule):
    """Integer positions at each exact event, built with rational times so ties are simultaneous."""
    assert min(levels)>=2 and rule in ('sync','clip')
    events={}
    for i,k in enumerate(levels):
        for j in range(1,k):
            phase=Fraction(j-1,k-1) if rule=='sync' else j
            events.setdefault(phase,[]).append(i)
    order=[list(range(len(levels)))]+[events[tau] for tau in sorted(events)]
    assert sum(map(len,order))==sum(levels)
    return order
def parallel(net,x,levels,rule='sync',scale=True,collect=False):
    """Batched positions share the global clock only. No token performs an extra transition.
    Stores the most recent K and V per token for forward execution and an optional trace.
    """
    B,T=x.shape[:2];assert T==len(levels)
    positions=t.arange(T,device=x.device)
    order=timeline(levels,rule)
    previous=[None]*net.depth
    stored=[];before=None
    for j,active in enumerate(order):
        if j==1 and scale:
            rates=x.new_tensor([multiplier(k,net.L) for k in levels])[None,:,None]
            x=x*rates
        full=len(active)==T
        ix=positions if full else t.as_tensor(active,dtype=t.long,device=x.device)
        mask=None if full else ix[:,None]>=positions[None,:]
        h=x if full else x.index_select(1,ix)
        for b in range(net.depth):
            q,k,v=net.project(h,b,ix)
            if collect:stored.append((active,b,k.clone(),v.clone()))
            if full:previous[b]=[k.contiguous(),v.contiguous()]
            elif t.is_grad_enabled():
                previous[b]=[old.index_copy(2,ix,value) for old,value in zip(previous[b],[k,v])]
            else:
                for old,value in zip(previous[b],[k,v]):old.index_copy_(2,ix,value)
            K,V=previous[b]
            h=net.finish(h,b,attend(q,K,V,mask,causal=full))
        if full:x=h
        elif t.is_grad_enabled():x=x.index_copy(1,ix,h)
        else:x.index_copy_(1,ix,h)
    return (x,stored) if collect else x
def read_phase(j,K,R,rule):
    assert 0<=j<K and min(K,R)>=2
    if rule=='clip':z=j
    elif rule=='sync':z=0 if j==0 else 1+(j-1)*(R-1)//(K-1)
    elif rule=='sync-linear':z=0 if j==0 else 1+(j-1)*(R-1)/(K-1)
    elif rule=='sync-nearest':z=0 if j==0 else 1+int(.5+(j-1)*(R-1)/(K-1))
    elif rule=='end':z=j+R-K
    elif rule=='rescale':z=round(j*(R-1)/(K-1))
    elif rule=='ordinary':z=int((j+.5)*R/K)
    elif rule=='linear':z=j*(R-1)/(K-1)
    elif rule=='last':z=R-1
    else:raise KeyError(rule)
    return min(R-1,max(z,0))
def blocks(levels):
    start=0
    for i,k in enumerate(levels):
        if k!=levels[start]:
            yield start,i,levels[start]
            start=i
    yield start,len(levels),levels[start]
@dataclass
class Segment:
    depth:int
    length:int
    kv:list
    def at(self,j,k,b,source):
        z=read_phase(j,k,self.depth,source)
        i=int(z)
        if z==i:return self.kv[i][b]
        return tuple(t.lerp(a,beta,z-i) for a,beta in zip(self.kv[i][b],self.kv[i+1][b]))
class Stream:
    """Sequential chunk execution. Each new block may use a different local budget."""
    def __init__(self,net,rule='sync',scale=True):
        self.net=net;self.rule=rule;self.scale=scale;self.cache=[];self.T=0
    def clone(self):
        obj=Stream(self.net,self.rule,self.scale)
        obj.cache=self.cache.copy();obj.T=self.T
        return obj
    def storage(self):
        return sum(h.untyped_storage().nbytes() for z in self.cache for i in z.kv for b in i for h in b)
    def add(self,x,K,rule=None,scale=None):
        net=self.net;rule=rule or self.rule
        if scale is None:scale=self.scale
        assert K>=2 and x.shape[1]>0
        n=x.shape[1];stop=self.T+n
        pos=t.arange(self.T,stop,device=x.device)
        mask=pos[:,None]>=t.arange(stop,device=x.device)[None,:] if self.T else None
        new=Segment(K,n,[])
        for j in range(K):
            if j==1 and scale:x=x*multiplier(K,net.L)
            current=[]
            for b in range(net.depth):
                q,k,v=net.project(x,b,pos)
                # Fused QKV may expose V as a view of three times the advertised bytes.
                def tight(a):return a if a.untyped_storage().nbytes()==a.element_size()*a.numel() else a.clone(memory_format=t.contiguous_format)
                k,v=tight(k),tight(v);current.append((k,v))
                pieces=[chunk.at(j,K,b,rule) for chunk in self.cache]+[(k,v)]
                ks,vs=(t.cat(parts,dim=2) for parts in zip(*pieces))
                x=net.finish(x,b,attend(q,ks,vs,mask,causal=self.T==0))
            new.kv.append(current)
        self.T=stop;self.cache.append(new)
        return x
def sequential(net,x,levels,rule='sync',scale=True,one=False,collect=False):
    B,T=x.shape[:2];assert T==len(levels)
    stream=Stream(net,rule,scale)
    runs=[(i,i+1,k) for i,k in enumerate(levels)] if one else blocks(levels)
    y=t.cat([stream.add(x[:,i:j],k) for i,j,k in runs],dim=1)
    assert stream.T==T
    width=B*net.kv*net.d*net.depth*2*x.element_size()
    assert stream.storage()==width*sum(levels)
    return (y,stream) if collect else y
