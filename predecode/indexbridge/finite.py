"""Finite-vocabulary bounds and the three coupled list rules in finite.md.

Usage: python finite.py 32 4 0.001
The returned hit guarantees are worst-case statements for every p,q with TV<=delta.
The function suggest() knows q, shared clocks, k and delta. The target function
knows only p and the shared clocks. No model or third-party dependency is needed.
"""
import argparse,json,math
from fractions import Fraction as F

def h(k,m,x):
 if k>m:return F(0)
 return math.prod(x*(m-t)/(m+x*(m-t)) for t in range(k))

def bounds(v,k,delta):
 """Exact rational arithmetic. The radius can be a decimal string."""
 d=F(str(delta))
 if not 0<=d<=1 or not 1<=k<v:raise ValueError('require 1<=k<v, 0<=delta<=1')
 if not d:return dict(exact=F(0)),dict(ordinary=F(0),smooth=F(0),hybrid=F(0),uniform=F(v-k,v))
 n=math.ceil(k/(2*d));a=math.ceil(1/d);b=(1-d)/(1+d)
 low=dict(simplex=F(1,math.comb(2*n+k-1,k)))
 if v>a:
  low['deletion']=max(F(0),(F(2*a,(a+1)**2) if k==1 else F(1,a+1))-F(k,v-a))
 if d>=F(v-1,v):low['all_vertices']=F(v-k,v)
 if v==2:low['binary']=min(d,F(1,2))
 high=dict(ordinary=d+(1-d)*h(k,v-2,d),smooth=h(k,v-1,v*d),
           hybrid=(v*d)**(k-1)*(1-b**k),uniform=F(v-k,v))
 assert max(low.values())<=min(high.values())
 return low,high

def target(p,clocks):
 return max(range(len(p)),key=lambda i:p[i]/clocks[i])

def suggest(q,clocks,k,delta,protocol):
 """Positive shared Exp(1) clocks. In a true tie we prefer the lower index."""
 if len(q)!=len(clocks) or not 1<=k<=len(q):raise ValueError('shape or budget')
 if protocol=='ordinary':
  return sorted((i for i in range(len(q)) if q[i]>0),key=lambda i:-q[i]/clocks[i])[:k]
 if protocol not in {'smooth','hybrid'}:raise ValueError('expected ordinary, smooth or hybrid')
 first=[target(q,clocks)] if protocol=='hybrid' else []
 order=sorted(range(len(q)),key=lambda i:-(q[i]+delta)/clocks[i])
 return (first+[i for i in order if i not in first])[:k]

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('alphabet',type=int)
 p.add_argument('budget',type=int)
 p.add_argument('tv',type=str)
 args=p.parse_args()
 low,high=bounds(args.alphabet,args.budget,args.tv)
 decimals=lambda x:{k:float(v) for k,v in x.items()}
 print(json.dumps(dict(lower=decimals(low),upper=decimals(high),best_rule=min(high,key=high.get),
                       interval=[float(max(low.values())),float(min(high.values()))]),indent=2))
