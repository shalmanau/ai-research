"""One-stream leave-one-out transformer and matched budget baselines."""
import torch as t
from torch import nn
from torch.nn import functional as F
import math
from route import routing
from pg_controls import BiLSTM,Twin
def budgets(n,d):
 return [(n-2+i)//d for i in range(d)]
class Block(nn.Module):
 def __init__(self,N,D,H,b,mode):
  super().__init__()
  self.n=N;self.d=D;self.h=H;self.b=b;self.mode=mode
  p=t.arange(N);di=p[:,None]-p[None,:]
  if isinstance(b,(tuple,list)):
   self.b=max(b); allowed=t.isin(di%N,t.tensor(b))
  else:allowed=di%N<=b if mode in ('ring','plain','pyramid') else None
  if mode in ('mlmrel','dualrel'):
   assert H==4
   dist=di.abs().float().log1p()
   if mode=='mlmrel':
    allowed=t.stack([-dist*4-(di<0)*9,-dist*4-(di>0)*9,-dist,dist*0])
   else:
    allowed=t.stack([-dist*6,-dist*3,-dist,dist*0]).masked_fill((di<0)[None],-t.inf)
  self.register_buffer('allowed',allowed,persistent=False)
  self.l1=nn.LayerNorm(D);self.l2=nn.LayerNorm(D)
  self.qkv=nn.Linear(D,3*D);self.proj=nn.Linear(D,D)
  self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
 def forward(self,x):
  B,N,D=x.shape;H=self.h;d=D//H
  q,k,v=self.qkv(self.l1(x)).view(B,N,3,H,d).permute(2,0,3,1,4).unbind(0)
  u=F.scaled_dot_product_attention(q,k,v,attn_mask=self.allowed,is_causal=self.mode in ('ar','dual'))
  if self.mode in ('ring','shift','pyramid'):
   left,right=x.chunk(2,dim=-1)
   x=t.cat((left,right.roll(self.b,dims=1)),dim=-1)
  x=x+self.proj(u.transpose(1,2).reshape(B,N,D))
  return x+self.ff(self.l2(x))
class Small(nn.Module):
 def __init__(self,mode,N=64,D=64,H=4,L=3,V=256):
  super().__init__()
  self.kwargs=dict(mode=mode,N=N,D=D,H=H,L=L,V=V)
  assert mode in ('ring','plain','shift','pyramid','four','binary','endpoint','local','reversed','mixed','mlm','mlmrel','lstm','twin','ar','dual','dualrel')
  self.mode=mode;self.V=V;self.d=D;self.N=N
  self.tok=nn.Embedding(V+1,D)
  self.pos=nn.Parameter(t.randn(N,D)*.04)
  if mode=='lstm':self.layers=BiLSTM(D)
  elif mode=='twin':self.layers=Twin(D)
  elif mode in ('four','binary','endpoint','local','reversed','mixed'):
   self.layers=routing(mode,N,L,D)
  else:
   if mode in ('shift','pyramid'):assert N==64 and L==3
   plan=[[0,1,2,3],[0,4,8,12],[0,16,32,47]] if mode=='shift' else [1,2,59] if mode=='pyramid' else budgets(N,L)
   self.layers=nn.Sequential(*(Block(N,D,H,b,mode) for b in plan))
  self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,V)
 def features(self,x):
  return self.layers(self.tok(x)+self.pos)
 def hidden(self,x):
  b,n=x.shape
  if self.mode in ('ring','plain','shift','pyramid','four','binary','endpoint','local','reversed','mixed'):
   z=self.features(x).roll(1,dims=1)
  elif self.mode in ('mlm','mlmrel','lstm','twin'):z=self.features(x)
  else:
   xx=t.cat((x,x.flip(1)),0) if self.mode in ('dual','dualrel') else x
   xx=F.pad(xx[:,:-1],(1,0),value=self.V)
   z=self.features(xx)
   if self.mode in ('dual','dualrel'):
    z=t.cat([z[:b,:,:self.d//2],z[b:].flip(1)[:,:,self.d//2:]],-1)
  return self.norm(z)
 def forward(self,x):
  return self.head(self.hidden(x))
 def loss(self,x,frac=.15,gen=None):
  if self.mode not in ('mlm','mlmrel'):
   return F.cross_entropy(self(x).flatten(0,1),x.flatten())
  B,N=x.shape
  inds=t.rand((B,N),generator=gen,device=x.device).topk(max(1,round(N*frac)),dim=1).indices
  idx=t.arange(B,device=x.device)[:,None],inds
  z=x.clone();z[idx]=self.V
  return F.cross_entropy(self.head(self.hidden(z)[idx]).flatten(0,1),x[idx].flatten())
 @t.no_grad()
 def pll(self,x):
  if self.mode not in ('mlm','mlmrel'):return self(x)
  n=self.N
  z=x[:,None,:].expand(-1,n,-1).reshape(-1,n)
  ans=[]
  for k,sub in enumerate(z.split(n)):
   masked=sub.clone();masked.fill_diagonal_(self.V)
   pos=t.arange(n,device=sub.device)
   ans.append(self.head(self.hidden(masked)[pos,pos]))
  return t.stack(ans)
