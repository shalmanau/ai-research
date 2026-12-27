"""Integrate pairs of nested activation counts over rational radii."""
from fractions import Fraction as F
import math,json
from pathlib import Path
from contamination import risk
C=math.comb
def joint(n,a,d):
 out={}
 if a==1:return {(n,n):F(1)}
 z=a/(1-a)
 y=d/(1-d) if d<1 else None
 for v in range(0,n+1):
  if d==1 and v!=n:continue
  for u in range(v+1):
   w=F(0)
   for i in range(u+1):
    for j in range(v-u+1):
     if d==1 and j>0:continue
     value=z*(i+v-u-j)+(y*(j+n-v) if y is not None else 0)
     w+=(-1)**(i+j)*C(u,i)*C(v-u,j)/(1+value)
   out[u,v]=C(n,v)*C(v,u)*w
 assert min(out.values())>=0 and sum(out.values())==1
 return out
def run():
 pairs=0;steps=0;trips=0
 for n in range(1,10):
  levels=[F(0),F(1,20),F(1,10),F(1,5),F(1,3),F(1,2),F(3,4),F(9,10),F(1)]
  for i,d in enumerate(levels):
   for a in levels[:i+1]:
    p=joint(n,a,d)
    pairs+=1
    for k in range(1,n+1):
     bound=risk(n+1,k,d)
     drop=bound['drop']
     nominal=F(0);rest=F(0)
     R={};T={}
     for (u,v),w in p.items():
      chosen=drop if v==n else F(0)
      nominal+=w*chosen
      rest+=w*((1-chosen)*max(0,u-k+1)+chosen*(n-min(u,k)))/n
      R[v]=R.get(v,0)+w*max(0,u-k+1)
      T[v]=T.get(v,0)+w*max(0,v-k+1)
     r=[R[v]/T[v] for v in sorted(T) if T[v]>0]
     assert r==sorted(r)
     steps+=max(0,len(r)-1)
     assert max(nominal,rest)<=bound['minimax']
     if a==d:assert max(nominal,rest)==bound['minimax']
     trips+=1
 return dict(radius_pairs=pairs,games=trips,monotonicity=steps)
if __name__=='__main__':
 result=run()
 Path('boost_range.json').write_text(json.dumps(result,indent=2))
 print(result)
