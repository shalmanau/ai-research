"""Exact integration of the residual-order miss for arbitrary positive mixtures."""
from fractions import Fraction as F
import itertools,json,math
from pathlib import Path
from finite_check import laws
Z=F(0);O=F(1)
def exact(p,q):
 n=len(p);counts=[Z]*n
 # Integrate the exact target winner i and ordinary winner j!=i.
 for i in range(n):
  if not p[i]:continue
  stop=p[i]/q[i] if q[i] else None
  for j in range(n):
   if j==i or not q[j]:continue
   start=p[j]/q[j]
   if stop is not None and stop<=start:continue
   remaining=[l for l in range(n) if l!=i and l!=j]
   cuts={start}
   for l in remaining:
    if q[l]:cuts.add(p[l]/q[l])
    if q[l]!=q[i]:cuts.add((p[l]-p[i])/(q[l]-q[i]))
   cuts=sorted(c for c in cuts if c>=start and (stop is None or c<stop))+[stop]
   for a,b in zip(cuts,cuts[1:]):
    mid=(a+b)/2 if b is not None else a+1
    for bits in itertools.product((0,1),repeat=n-2):
     slope=q[j];intercept=1-p[j]
     for l,extra in zip(remaining,bits):
      if extra:u,w=q[l],-p[l]
      else:u,w=q[l]-q[i],p[i]-p[l]
      if u*mid+w>0:slope+=u;intercept+=w
     left=intercept+slope*a
     if b is None:
      assert slope>0;area=O/(slope*left)
     else:area=(b-a)/(left*(intercept+slope*b))
     z=sum(bits);free=n-2-z
     for y in range(free+1):
      counts[1+z+y]+=p[i]*q[j]*area*(-1)**y*math.comb(free,y)
  if q[i]:
   rates=sum(max(Z,p[i]*q[l]/q[i]-p[l]) for l in range(n))
   counts[0]+=p[i]/(1+rates)
 assert sum(counts)==1 and min(counts)>=0
 return [sum(counts[k:]) for k in range(1,n)]
def formula(n,k,d):
 return d*math.prod((n-j)*d/(1+(n-j)*d) for j in range(2,k+1))
def run():
 total=0;sharp=0;under=0;relax=0;example=None
 for n,g in ((2,4),(3,3),(4,2)):
  dist=[tuple(F(x,g) for x in p) for p in laws(n,g)]
  for q,r in itertools.product(dist,repeat=2):
   for d in (F(1,10),F(1,3),F(4,9),F(3,5),F(4,5)):
    p=[(1-d)*a+d*b for a,b in zip(q,r)]
    for k,err in enumerate(exact(p,q),1):
     total+=1
     G=formula(n,k,d)
     assert err<=d
     if q[0]==1 and r[1]==1:assert err==G;sharp+=1
     if k==1 or (n-1)*(d/(1-d))**2<=k-1:
      assert err<=G;under+=1
     elif err>G:
      relax+=1
      if example is None:example=[n,k,str(d),list(map(str,q)),list(map(str,r)),str(G),str(err)]
 return dict(tested=total,attained=sharp,exact_upper=under,over_G_outside_condition=relax,first_exception=example)
if __name__=='__main__':
 out=run();print(out)
 Path('mixture_check.json').write_text(json.dumps(out,indent=2))
