"""Artificial two-view datasets. Does not read any external files or corpora."""
import numpy as np
import torch as t
import torch.nn.functional as F

def make(rng,n,bs,dev='cpu',family='mixed',overlap=None):
    U=lambda *s: t.rand(bs,*s,device=dev)
    N=lambda *s: t.randn(bs,*s,device=dev)
    rg=rng.uniform
    # Hidden items are sparse collections of common and rare attributes and topics.
    # Split the latent content into a global part and uneven clusters.
    d=int(rg(1.0,4.)*n)
    k=int(rg(.08,.75)*n)+4
    idx=t.arange(n,device=dev)
    groups=t.randint(0,k,(bs,n),device=dev)
    if family=='mixed': family=rng.choice(['discrete','soft','soft','projection'])
    scores=t.exp(N(d)*float(rg(.4,1.8)))
    topic=F.one_hot(groups,k).float()
    a=N(n).mul_(.5).clamp_(-1.,1.).exp()
    cut=rg(3.,13.)
    freq=a[:,:,None]*(scores/scores.sum(1,keepdim=True))[:,None,:]*cut
    latent=(U(n,d)<freq).float()
    shared=rg(.40,.98)
    m=rng.integers(1,6)
    conf=rg(.25,1.)
    groupbank=(U(k,int(m)*k)<float(rg(.4,2.0)/k)).float()
    attr=topic@groupbank
    amp=rg(.25,1.4)
    common=rg(.15,.55)
    sigma=float(rg(.12,.6))
    v=t.cat([latent,attr,topic],-1)
    count=v.sum(-1)+a*4
    def view():
        aa=t.cat([(U(n,d)<freq).float(), (U(n,attr.size(-1))<.55/k).float(), (U(n,k)<.4/k).float()],-1)
        prob=t.cat((t.full((d,),shared,device=dev),t.full((attr.size(-1)+k,),conf,device=dev)))
        x=t.where(U(n,v.size(-1))<prob,v,aa)
        w=(U(v.size(-1))*.9+.55)
        w[:,d:]*=amp
        w=w*t.log(n/(x.sum(1)+1)).clip(.15,7).pow(float(rg(.0,1.5)))
        x=(x+.02)*(w[:,None,:])
        u=F.normalize(x,dim=-1)
        raw=u@u.transpose(1,2)
        if family=='discrete':g=raw
        else:
            width=int(rg(28,220))
            y=F.normalize(u@N(v.size(-1),width),dim=-1)
            k2=y@y.transpose(1,2)
            if family=='projection':g=k2.clip(min=0)**float(rg(1.,2.))
            else:g=common*(k2.clip(min=0)**float(rg(1.,2.)))+raw
        g=g**float(rg(.75,1.4))
        g.diagonal(dim1=-2,dim2=-1).zero_()
        length=(count*(1+N(n)*sigma*.6)).clip(min=1.).round()
        if rng.random()<.14:length.fill_(1)
        return g,length
    g,l=view();h,r=view()
    overlap=overlap if overlap is not None else (1. if rng.random()<.62 else float(rg(.7,.95)))
    # Replace some target nodes by new items with their own geometry.
    common_count=int(n*overlap+.5)
    if common_count<n:
        temp,mx=view()
        mm=(idx>=common_count)[None,:]
        s=U(n).argsort(-1)
        b=t.arange(bs,device=dev)[:,None]
        h=t.where(mm[:,None,:]|mm[:,:,None],temp[b[:,:,None],s[:,:,None],s[:,None,:]],h)
        r=t.where(mm,mx.gather(1,s),r)
    p=U(n).argsort(-1)
    b=t.arange(bs,device=dev)[:,None]
    h=h[b[:,:,None],p[:,:,None],p[:,None,:]]
    r=r.gather(1,p)
    match=p.argsort(-1)
    match[:,common_count:]=-1
    return (g,h,l,r),match
