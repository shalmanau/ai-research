"""Small causal looped decoder. Each message after the first pass has an explicit intervention point."""
from dataclasses import dataclass,asdict
import torch as t
from torch import nn
import torch.nn.functional as F
import math
@dataclass(frozen=True)
class Config:
    vocab:int=4096
    width:int=192
    heads:int=3
    ff:int=512
    depth:int=2
    T:int=128
    eps:float=1e-5

class RMS(nn.Module):
    def __init__(self,width,eps):
        super().__init__()
        self.weight=nn.Parameter(t.ones(width));self.eps=eps
    def forward(self,x):
        return F.rms_norm(x,(x.shape[-1],),self.weight,self.eps)

def rotate(x,c,s):
    a,b=x.chunk(2,-1)
    return t.cat([a*c-b*s,b*c+a*s],-1)
class Block(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        d=cfg.width;ff=cfg.ff
        self.ln1=RMS(d,cfg.eps);self.ln2=RMS(d,cfg.eps)
        self.qkv=nn.Linear(d,3*d,bias=False);self.proj=nn.Linear(d,d,bias=False)
        self.up=nn.Linear(d,2*ff,bias=False);self.down=nn.Linear(ff,d,bias=False)
    def forward(self,x,c,s):
        B,T,D=x.shape;H=self.cfg.heads
        y=self.ln1(x)
        if T==1:
            v=F.linear(y,self.qkv.weight[2*D:]);out=v
        else:
            q,k,v=self.qkv(y).reshape(B,T,3,H,D//H).transpose(1,3).unbind(2)
            vtype=v.dtype;cc=c[:T].to(vtype);ss=s[:T].to(vtype)
            q=rotate(q,cc,ss);k=rotate(k,cc,ss)
            out=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D)
        x=x+self.proj(out).float()
        g,u=self.up(self.ln2(x)).chunk(2,-1)
        return x+self.down(F.silu(g)*u).float()

class Decoder(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        d=cfg.width;h=d//cfg.heads;assert d%cfg.heads==0 and h%2==0
        self.prefix=nn.Parameter(t.empty(1,1,d))
        self.embedding=nn.Embedding(cfg.vocab,d)
        self.blocks=nn.ModuleList([Block(cfg) for i in range(cfg.depth)])
        self.last=RMS(d,cfg.eps)
        self.level=nn.Parameter(t.empty(1,1,d))
        self.time=nn.Parameter(t.empty(1,1,d))
        self.apply(self.init)
        for p in (self.prefix,self.level,self.time):nn.init.normal_(p,0.,.02)
        theta=10000.**(-t.arange(0,h,2)/h)
        z=t.outer(t.arange(2049).float(),theta)
        self.register_buffer('cos',z.cos(),persistent=False);self.register_buffer('sin',z.sin(),persistent=False)
    def init(self,m):
        if isinstance(m,(nn.Embedding,nn.Linear)):
            nn.init.normal_(m.weight,std=.02)
    def enter(self,u):
        return t.cat([self.prefix.expand(len(u),-1,-1),self.embedding(u)],1)
    def advance(self,h):
        for layer in self.blocks:h=layer(h,self.cos,self.sin)
        return h
    def read(self,h):
        return F.linear(self.last(h[:,1:]),self.embedding.weight).float()
    def modify(self,h,mode,K):
        alpha=(K-1)/5.0
        if mode in ('fixed','free','step'):return h
        if mode=='scale':return h*alpha
        if mode=='clock':return t.cat([alpha*h[:,:1],h[:,1:]],1)
        if mode=='rest':return t.cat([h[:,:1],alpha*h[:,1:]],1)
        if mode=='vector':return h+self.level*math.log(alpha)
        if mode=='prefix':return t.cat([h[:,:1]+self.level*math.log(alpha),h[:,1:]],1)
        raise KeyError(mode)
    def forward(self,u,k,mode='free',hint=None,retain=False):
        if hint is None:hint=k
        x=self.enter(u);xs=[x] if retain else None
        for i in range(k):
            if i==1:x=self.modify(x,mode,hint)
            if mode=='step':x=x+self.level*math.log((hint-1)/5.)+self.time*((hint-1-i)/5.)
            x=self.advance(x)
            if retain:xs.append(x)
        return xs if retain else self.read(x)
def trainable(m,mode):
    for p in m.parameters():p.requires_grad_(True)
    if mode!='step':m.time.requires_grad_(False)
    if mode not in ('step','vector','prefix'):m.level.requires_grad_(False)
    return [p for p in m.parameters() if p.requires_grad]
