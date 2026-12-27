"""Independent finite searches for the review. No imports from guard."""
from fractions import Fraction as F
import functools,itertools,json,math
from pathlib import Path
def allocations(n,g):
 if n==1:yield (g,);return
 for a in range(g+1):
  for b in allocations(n-1,g-a):yield (a,)+b
@functools.lru_cache(maxsize=12000)
def survival(rates,k):
 # Conditional on i being drawn by the target, T~Exp(1).
 # Each competitor has exactly one clock. Delete it after its first tick.
 if k<=0:return F(1)
 if len(rates)<k:return F(0)
 return sum(r*survival(rates[:i]+rates[i+1:],k-1) for i,r in enumerate(rates))/(1+sum(rates))
def hit(p,s,k):
 value=F(0)
 for x,y in zip(p,s):
  if x==0 or y==0:continue
  rates=tuple(sorted(x*t/y-w for w,t in zip(p,s) if x*t>w*y))
  value+=x*(1-survival(rates,k))
 return value
def miss(k,m,d):
 if k>m:return F(0)
 return math.prod((d*(m-t))/(m+d*(m-t)) for t in range(k))
def exhaustive():
 trials=0;rows=0;sharp=0
 for n,g in ((2,9),(3,7),(4,5)):
  laws=[tuple(F(x,g) for x in p) for p in allocations(n,g)]
  for p,q in itertools.product(laws,repeat=2):
   d=sum(max(F(0),x-y) for x,y in zip(p,q))
   for take in itertools.product((0,1),repeat=n):
    if any(u and y==0 for u,y in zip(take,q)):continue
    s=tuple(y*u for y,u in zip(q,take))
    b=sum(s);L=sum(take)
    M=sum(min(x,y) for x,y in zip(p,s))
    D=b-M
    assert D<=d
    rows+=1
    for k in range(1,n+1):
     actual=hit(p,s,k)
     partial=M*(1-miss(k,L-1,D))
     full=(1-d)*(1-miss(k,n-2,d)) if s==q else F(0)
     universal=max(F(0),b-d)*(1-(d/(1+d))**k)
     assert actual>=max(full,partial) and partial>=universal
     if 0<D<b<1 and actual==partial and k<L:sharp+=1
     trials+=1
 return dict(pqs=rows,thresholds=trials,nontrivial_equalities=sharp)
def witnesses():
 tested=0
 for L in range(2,8):
  for b in (F(1,3),F(2,3),F(1)):
   for d in (b/4,b/2,3*b/4):
    cutoff=min(b-d,d/(L-1))
    h=1+int((1-b)/cutoff)
    p=(b-d,)+(F(0),)*(L-1)+((1-b+d)/h,)*h
    s=(b-d,)+(d/(L-1),)*(L-1)+(F(0),)*h
    q=s[:L]+((1-b)/h,)*h
    assert min(q[:L])>max(q[L:]) and sum(p)==sum(q)==1
    assert sum(abs(a-c) for a,c in zip(p,q))==2*d
    for k in range(1,L+2):
     assert hit(p,s,k)==(b-d)*(1-miss(k,L-1,d))
     tested+=1
 return tested
def hidden_games():
 # Fixed-cardinality support games for the converse with partial distributions.
 cases=0;maps=0
 for v in range(1,5):
  universe=range(v)
  sets=[list(itertools.combinations(universe,n)) for n in range(1,v+1)]
  for A in sets:
   for B in sets:
    for K in range(1,len(B[0])+1):
     def guesses(y):
      mass=[y.count(i) for i in universe]
      return sum(sum(sorted((mass[i] for i in b),reverse=True)[:K]) for b in B)
     best=guesses(tuple(a[0] for a in A))
     for f in itertools.product(*A):
      assert guesses(f)<=best
      maps+=1
     cases+=1
 return dict(games=cases,compared_choices=maps)
def counts():
 # An actual finite-alphabet counterexample to treating B_K as a pointwise upper bound.
 p=(F(1,2),F(1,2));s=(F(1),F(0))
 assert hit(p,s,1)==F(1,2)>F(1,3)
 return dict(partial=exhaustive(),sharp_witnesses=witnesses(),fixed_cardinality=hidden_games())
if __name__=='__main__':
 result=counts()
 Path('review_minimax.json').write_text(json.dumps(result,indent=2))
 print(result)
