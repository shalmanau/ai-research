"""Attention-free feedforward layers with parameter-free channel routing."""
import torch as t
from torch import nn
class Route(nn.Module):
 def __init__(self,width,offsets,repeats):
  super().__init__()
  assert width%len(offsets)==0
  self.offsets=offsets
  self.body=nn.ModuleList(nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width)) for _ in range(repeats))
 def forward(self,x):
  y=t.cat([z.roll(d,1) if d else z for z,d in zip(x.chunk(len(self.offsets),-1),self.offsets)],-1)
  for m in self.body:y=y+m(y)
  return y
def routing(mode,N,L,D):
 assert N==64 and L==3
 if mode=='four':levels=[[0,1,2,3],[0,4,8,12],[0,16,32,47]]
 elif mode=='binary':levels=[[0,b] for b in (1,2,4,8,16,31)]
 elif mode=='reversed':levels=[[0,b] for b in (31,16,8,4,2,1)]
 elif mode=='mixed':levels=[[0,b] for b in (1,31,2,16,4,8)]
 elif mode=='endpoint':levels=[[0,b] for b in (20,21,21)]
 elif mode=='local':levels=[[0,b] for b in (1,2,59)]
 else:raise ValueError(mode)
 return nn.Sequential(*(Route(D,z,6//len(levels)) for z in levels))
