"""One state per position. Compute all local bridge odds with one shared feature scan."""
import math,torch as t,torch.nn as nn,torch.nn.functional as F
class Permute(nn.Module):
    def __init__(self,width,shift):
        super().__init__()
        self.shift=shift
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
    def forward(self,x):
        d=self.shift
        l,r=x.chunk(2,-1)
        # Exact left-context construction, no wrap. Empty states at the edges never reach a supervised site.
        z=t.cat([l[:,d:],r[:,:-d]],dim=-1)
        return z+self.ff(z)
class Read(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.ln=nn.LayerNorm(width)
    def forward(self,x):
        return self.ln(x+self.ff(x))
class JoinNet(nn.Module):
    def __init__(self,D=96,R=16,V=28,kind='shift',**opts):
        super().__init__()
        self.D=D;self.R=R;self.V=V;self.kind=kind
        self.E=nn.Embedding(V,D)
        depth=int(math.log2(R));assert 2**depth==R
        self.backbone=nn.Sequential(*(Permute(D,2**i) for i in range(depth)))
        self.read=Read(D)
        self.head=nn.Linear(D,V)
        # Conditional order comparator. U[a,b]-U[b,a] changes sign on exchange.
        self.order=nn.Embedding(V*V,D)
        nn.init.normal_(self.order.weight,std=.03)
    def windows(self,x):
        # z[:,t] covers exactly x[:,t:t+R].
        z=self.backbone(self.E(x))
        return z.chunk(2,-1)
    def pair(self,left,right,gap,sites):
        return t.cat([left[:,:sites],right[:,self.R+gap:self.R+gap+sites]],-1)
    def orient(self,f,a,b):
        aa=self.order(a*self.V+b)
        bb=self.order(b*self.V+a)
        return ((aa-bb)*f).sum(-1)
    def features(self,x):
        # For x of length n+2R, we have n+1 gaps, n positions, n-1 transpositions.
        left,right=self.windows(x)
        n=x.size(1)-2*self.R
        fused=t.cat([self.pair(left,right,j,n+1-j) for j in range(3)],1)
        return self.read(fused).split([n+1,n,n-1],dim=1)
    def forward(self,x):
        empty,skip,order=self.features(x)
        observed=x[:,self.R:-self.R]
        v=self.head(t.cat([empty,skip],1))
        empty,skip=v.split([observed.shape[1]+1,observed.shape[1]],1)
        orient=self.orient(order,observed[:,:-1],observed[:,1:])
        return empty,skip,orient
    def objective(self,x,eta=.25,blank=True):
        blank_logits,one,ordr=self(x)
        ys=x[:,self.R:-self.R]
        # Uniform priors across the skip and real join constructions.
        loss0=-blank_logits[:,:-1].log_softmax(-1)[:,:,0].mean()
        loss1=F.cross_entropy(one.flatten(0,1),ys.flatten())
        # Exclude identical characters from the training risk of the order estimator.
        valid=ys[:,:-1]!=ys[:,1:]
        loss2=(F.softplus(-ordr)*valid).sum()/valid.sum().clamp(min=1)
        total=(.5*(loss0+loss1) if blank else loss1)+eta*loss2
        return total,t.stack([loss0.detach(),loss1.detach(),loss2.detach()])
    @t.no_grad()
    def odds(self,x):
        empty,skip,order=self(x)
        a=x[:,self.R:-self.R]
        sub=skip-skip.gather(-1,a[...,None])
        insert=empty-empty[:,:,:1]
        return insert,sub,-order
