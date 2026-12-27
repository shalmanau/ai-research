"""One token receives an additional mixture weight bounded by delta. No model dependencies."""
import math
from fractions import Fraction as F

def risk(v,k,delta):
 """Exact list minimax for a fixed exponential target, any q and unknown i, alpha<=delta."""
 if not 1<=k<v:raise ValueError('require 1<=k<v')
 d=F(str(delta))
 if not 0<=d<=1:raise ValueError('require 0<=delta<=1')
 if d==0:return dict(excess=F(0),all_active=F(0),drop=F(0),uniform=F(0),other=F(0),minimax=F(0))
 s=(v-1)*d*math.prod((v-j)*d/(1+(v-j)*d) for j in range(2,k+1))
 all_active=math.prod(t*d/(1+(t-1)*d) for t in range(1,v))
 drop=min(F(1),s/(v*all_active))
 return dict(excess=s,all_active=all_active,drop=drop,uniform=s/v,other=(s-all_active)/(v-1),
             minimax=max(s/v,(s-all_active)/(v-1)))
def choose(q,clocks,k,delta,drop,rng):
 """Input delta and drop as floats. The RNG supplies independent tie mixing."""
 v=len(q)
 j=max(range(v),key=lambda x:q[x]/clocks[x])
 t=clocks[j]/q[j]
 # The candidate set for every possible boost is an initial segment
 # of one ordering of the residual clocks. This ordering uses no delta.
 order=sorted((i for i in range(v) if i!=j),key=lambda i:clocks[i]-q[i]*t)
 if drop:
  last=order[-1]
  all_active=(clocks[last]-q[last]*t)*(1-delta)<delta*t
  if all_active and rng.random()<drop:return order[:k]
 return [j]+order[:k-1]
