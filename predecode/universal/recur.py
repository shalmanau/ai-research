"""One learned exchange rule reused over the Cartesian product of unaligned graphs."""
import math
import torch as t
import torch.nn as nn
import torch.nn.functional as F

def center(x):
    y=x-x.mean(-1,True)
    return y-y.mean(-2,True)
def standard(x):
    x=center(x)
    return x/x.square().mean((-1,-2),True).clamp(min=1e-14).sqrt()
def calibrate(x):
    x=center(x)
    v=x.square()
    return x/(v.mean(-1,True)*v.mean(-2,True)).clamp(min=1.e-24).pow(.25)
def ranknormal(x):
    # Ties take the same midrank. No input-order tie breaking.
    n=x.size(1)
    y=x.transpose(1,2).contiguous()
    z=t.sort(y,dim=-1).values
    ranks=(t.searchsorted(z,y)+t.searchsorted(z,y,right=True))/n
    return (t.erfinv((ranks-1).clamp(-.9998,.9998))*math.sqrt(2)).transpose(1,2)
def side(x,length):
    n=x.size(1)
    x=x.contiguous()
    idx=[0,1,2,4,8,16,n//8,n//4]
    def desc(h):
        y=h.sort(dim=-1,descending=True).values
        return t.cat((y[:,:,idx],y.mean(2,True),y.std(2,keepdim=True),y[:,:,:5].mean(2,True),h.diagonal(dim1=1,dim2=2).unsqueeze(-1)),2)
    raw=center(x)
    raw.diagonal(dim1=-1,dim2=-2).zero_()
    a=F.normalize(raw,dim=-1)
    d1=desc(x)
    d2=desc(a@a)
    d3=desc(a@a@a)
    d=ranknormal(t.cat([length.unsqueeze(-1),d1,d2,d3],2))
    nearby=a*(a>=a.topk(12,2).values[:,:,-1:])
    descs=[d[:,:,1:13],d[:,:,13:],ranknormal(nearby@d),d]
    ed=[F.normalize(raw.sign()*raw.abs().pow(p),dim=-1) for p in (.75,1.35,.48)]
    # additional, degree-corrected view
    b=F.normalize(raw.clamp(min=0),dim=-1)
    c=b@b
    c.diagonal(dim1=-1,dim2=-2).zero_()
    orth=F.normalize(b-(c*b).sum(-1,True)/c.square().sum(-1,True).clamp(min=1.e-7)*c,dim=-1)
    ed.append(orth)
    return descs,ed
def seed_features(a,b):
    # Symmetric pair features. The two sides can have entirely unrelated encoders.
    s,t0=a[-1][:,:,:1],b[-1][:,:,:1].transpose(1,2)
    z=[s*t0,(s-t0).abs(),((s+t0)*.5).abs()]
    for x,y in zip(a,b):
        cross=x@y.transpose(1,2)
        v=F.normalize(x,dim=2)@F.normalize(y,dim=2).transpose(1,2)
        z.extend([standard(cross),standard(v),(x.square().mean(2,True)-y.square().mean(2)[:,None,:]).abs()])
    return t.stack(z,3)
def balance(x,nround=6):
    p=(x-x.amax(2,True)).clamp(-38,0).exp()
    for _ in range(nround):
        p=p/p.sum(1,True)
        p=p/p.sum(2,True)
    return p
def ff(d,h):
    return nn.Sequential(nn.Linear(d,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,1))
class Exchange(nn.Module):
    def __init__(self,width=24):
        super().__init__()
        self.width=width
        self.seed=ff(15,width)
        self.update=ff(15+1+8+5,width)
        self.temp=nn.Parameter(t.tensor([.7,1.,1.7,-.08]))
    def setup(self,g,h,a,b):
        x,l=side(g,a)
        y,r=side(h,b)
        return seed_features(x,y).clamp(-6,6),t.stack(l,1),t.stack(r,1)
    def forward(self,g,h,a,b,steps=6,detach=False,history=False):
        z,A,B=self.setup(g,h,a,b)
        s=self.seed(z).squeeze(3)+self.temp[0]*(.45*z[:,:,:,0]+.5*z[:,:,:,4]+.3*z[:,:,:,10]+.5*z[:,:,:,13])
        s=center(s)
        p=balance(s)
        traj=[p]
        prev=t.zeros_like(p)
        for _ in range(steps):
            if detach:p=p.detach()
            m=A@p[:,None]@B.transpose(-1,-2)
            loc=calibrate(m)
            glob=standard(m)
            st=t.stack([s,prev,p.sqrt(),(p.amax(2,True)+p.amax(1,True))*.5,p*math.sqrt(p.size(-1)),(s*p).sum(2,True)+(s*p).sum(1,True)],3)
            inp=t.cat([z,st,loc.permute(0,2,3,1),glob.permute(0,2,3,1)],3)
            raw=self.update(inp.clamp(-8,8)).squeeze(3)
            out=raw+self.temp[1]*s+self.temp[2]*loc[:,0]+self.temp[3]*prev
            prev=loc[:,0].detach() if detach else loc[:,0]
            p=balance(out)
            if history:traj.append(p)
        return traj if history else p
