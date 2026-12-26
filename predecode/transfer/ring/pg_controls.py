"""Dense conditional comparison models with no path to a token from itself."""
from torch import nn
import torch as t
from torch.nn import functional as F
def feed(width,intermediate):
 return nn.Sequential(nn.LayerNorm(width),nn.Linear(width,intermediate),nn.GELU(),nn.Linear(intermediate,width))
class BiLSTM(nn.Module):
 """One bidirectional layer. Multiple coupled layers would leak."""
 def __init__(self,width):
  super().__init__()
  self.rnn=nn.LSTM(width,72,batch_first=True,bidirectional=True)
  self.merge=nn.Linear(144,width)
  self.ff=feed(width,96)
 def forward(self,x):
  f,b=self.rnn(x)[0].chunk(2,-1)
  f=F.pad(f[:,:-1],(0,0,1,0));b=F.pad(b[:,1:],(0,0,0,1))
  y=self.merge(t.cat([f,b],-1))
  return y+self.ff(y)
class ConvStage(nn.Module):
 """Convolution on two offsets with layer norm and a feedforward channel block."""
 def __init__(self,width,radius):
  super().__init__()
  self.radius=radius;self.pre=nn.LayerNorm(width)
  self.mix=nn.Linear(width*2,width)
  self.ff=feed(width,2*width)
 def forward(self,x):
  z=self.pre(x);s=self.radius
  past=F.pad(z[:,:-s],(0,0,s,0))
  y=x+self.mix(t.cat([z,past],-1))
  return y+self.ff(y)
class Twin(nn.Module):
 """Two separate causal dilated convolutions, followed by nonlinear combination."""
 def __init__(self,width):
  super().__init__()
  def tower():
   return nn.Sequential(nn.Linear(width,width//2),*(ConvStage(width//2,2**i) for i in range(6)))
  self.left=tower();self.right=tower()
  self.merge=feed(width,160)
 def forward(self,x):
  a=self.left(x);b=self.right(x.flip(1)).flip(1)
  u=F.pad(a[:,:-1],(0,0,1,0));v=F.pad(b[:,1:],(0,0,0,1))
  y=t.cat([u,v],-1)
  return y+self.merge(y)
