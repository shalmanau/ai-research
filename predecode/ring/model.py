"""One stream. At layer l, position i has read the interval [i-sum b, i] mod N."""
import math,numpy as np,torch as t,torch.nn as nn,torch.nn.functional as F
def schedule(N,L):
    return [((i+1)*(N-2))//L-(i*(N-2))//L for i in range(L)]
class Block(nn.Module):
    def __init__(self,width,H,N,k,setting):
        super().__init__()
        self.qkv=nn.Linear(width,3*width,bias=False)
        self.proj=nn.Linear(width,width,bias=False)
        self.ff=nn.Sequential(nn.Linear(width,width*4),nn.GELU(),nn.Linear(width*4,width))
        self.attln=nn.LayerNorm(width);self.ffln=nn.LayerNorm(width)
        self.H=H;self.width=width;self.k=k;self.setting=setting
        i=t.arange(N);d=i[:,None]-i
        self.register_buffer('offset',d+N-1,persistent=False)
        if setting in ('ring','plain','leak','far'):
            allowed=d.remainder(N)<=k
        elif setting in ('causal','bi'):allowed=d>=0
        elif setting=='mlm':allowed=t.ones_like(d,dtype=t.bool)
        else:raise ValueError(setting)
        self.register_buffer('allowed',allowed,persistent=False)
        # Shared form and parameter count. Learned signed relative-position bias per head.
        self.bias=nn.Parameter(t.zeros(H,2*N-1))
    def forward(self,x):
        B,N,D=x.shape
        z=self.attln(x)
        q,k,v=self.qkv(z).view(B,N,3,self.H,D//self.H).permute(2,0,3,1,4).unbind(0)
        bias=self.bias[:,self.offset].masked_fill(~self.allowed,-t.inf)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=bias[None].to(q.dtype))
        if self.setting in ('ring','far','leak'):
            # Both paths read pre-layer states. Never roll the attention output itself.
            left,right=x.chunk(2,-1)
            x=t.cat((left,right.roll(self.k,1)),-1)
        x=x+self.proj(y.transpose(1,2).reshape(B,N,D))
        return x+self.ff(self.ffln(x))
class RingLM(nn.Module):
    def __init__(self,mode,N=66,V=4096,D=96,H=4,L=4):
        super().__init__()
        assert L%2==0 and D%H==0 and D%2==0 and N>=L+2
        self.mode=mode;self.N=N;self.V=V;self.D=D
        self.embedding=nn.Embedding(V,D)
        b=schedule(N,L)
        if mode=='leak':b[-1]+=1
        self.layers=nn.ModuleList(Block(D,H,N,b[i],mode) for i in range(L))
        self.norm=nn.LayerNorm(D)
        self.apply(self.init)
        with t.no_grad():
            for mod in self.layers:
                mod.proj.weight.div_(math.sqrt(2*L));mod.ff[-1].weight.div_(math.sqrt(2*L))
    def init(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if getattr(m,'bias',None) is not None:nn.init.zeros_(m.bias)
    def encode(self,x):
        n=x.shape[1];m=self.mode
        if m=='bi':
            a,b=x,x.flip(1)
            for i,block in enumerate(self.layers):
                if i%2==0:a=block(a)
                else:b=block(b)
            left=F.pad(a[:,:-1],(0,0,1,0))
            right=F.pad(b[:,:-1],(0,0,1,0)).flip(1)
            z=(left+right)*(.5**.5)
        else:
            for block in self.layers:x=block(x)
            if m in ('ring','plain','leak','far'):z=x.roll(1,1)
            elif m=='causal':z=F.pad(x[:,:-1],(0,0,1,0))
            else:z=x
        return self.norm(z)
    def forward(self,ids,ix=None):
        h=self.encode(self.embedding(ids))
        if ix is not None:h=h.reshape(-1,self.D)[ix]
        return F.linear(h,self.embedding.weight)
@t.no_grad()
def invariance(net,device):
    n=net.N
    x=t.randint(1,net.V,(1,n),device=device).expand(n,-1).clone()
    i=t.arange(n,device=device)
    y=x.clone();y[i,i]=1+(y[i,i]%(net.V-1))
    a=net(x,i*(n+1));b=net(y,i*(n+1))
    return (a-b).abs().amax(-1).cpu().numpy()
def topology(net):
    # Boolean graph reachability, independent of weights.
    n=net.N
    A=np.eye(n,dtype=bool)
    for layer in net.layers:
        A=layer.allowed.cpu().numpy()@A
    return np.roll(A,1,axis=0)
