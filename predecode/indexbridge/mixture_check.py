"""Exact integration of the residual-order miss for arbitrary positive mixtures."""
from fractions import Fraction as F
import itertools,json,math
from pathlib import Path
from finite_check import laws
Z=F(0);O=F(1)
def exact(p,q,detail=False):
 n=len(p);counts=[Z]*n;allrows=[]
 # Integrate the exact target winner i and ordinary winner j!=i.
 for i in range(n):
  if not p[i]:allrows.append([Z]*(n-1));continue
  before=counts.copy()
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
  row=[a-b for a,b in zip(counts,before)]
  assert min(row)>=0 and sum(row)==p[i]
  allrows.append([sum(row[k:]) for k in range(1,n)])
 assert sum(counts)==1 and min(counts)>=0
 if detail:return allrows
 return [sum(counts[k:]) for k in range(1,n)]
def formula(n,k,d):
 return d*math.prod((n-j)*d/(1+(n-j)*d) for j in range(2,k+1))
def run():
 total=0;single=0;rows=0;sharp=0;TV=0
 for n,g in ((2,4),(3,3),(4,2),(5,2)):
  dist=[tuple(F(x,g) for x in p) for p in laws(n,g)]
  for q,r in itertools.product(dist,repeat=2):
   for d in (F(0),F(1,10),F(1,3),F(4,9),F(3,5),F(4,5),F(1)):
    p=[(1-d)*a+d*b for a,b in zip(q,r)]
    detail=exact(p,q,detail=True)
    for k,col in enumerate(zip(*detail),1):
     total+=1
     G=formula(n,k,d)
     for x,mass in zip(col,r):
      assert x<=formula(n,k,d*mass)
      rows+=1
     err=sum(col)
     assert err<=sum(formula(n,k,d*x) for x in r)<=G
     if any(a==0 and b==1 for a,b in zip(q,r)):
      assert err==G;sharp+=1
     if k==1:single+=1
  for d in (F(1,10),F(1,3),F(4,9),F(3,5),F(4,5)):
   p=(O,)+(Z,)*(n-1);q=(1-d,d)+(Z,)*(n-2)
   for k,x in enumerate(exact(p,q),1):
    assert x==d*(n-k)/(n-1);TV+=1
 return dict(tested=total,single=single,individual_target_bounds=rows,attained=sharp,deletion_counterexample=TV)
if __name__=='__main__':
 out=run();print(out)
 Path('mixture_check.json').write_text(json.dumps(out,indent=2))
