"""Finite stars for priority-consistent target selection on empirical distributions."""
from collections import Counter
import itertools,json,math,random
from fractions import Fraction as F
from pathlib import Path
C=math.comb
def compositions(v,m):
 if v==1:
  yield (m,)
  return
 for a in range(m+1):
  for b in compositions(v-1,m-a):yield (a,)+b
def add(x,i):return x[:i]+(x[i]+1,)+x[i+1:]
def check(v,M,f):
 previous={};tests=0;roles=0
 for m in range(0,M):
  counts=Counter()
  for x in compositions(v,m):
   g=[f(add(x,i)) for i in range(v)]
   fixed=[i for i in range(v) if g[i]==i]
   assert len(set(g))==len(fixed)
   if m:
    assert f(x) in fixed
    assert all(t in (i,f(x)) for i,t in enumerate(g))
   counts[len(fixed)]+=1
   if m+1<M:
    ranks=[]
    for i in fixed:
     y=add(x,i)
     t=sum(f(add(y,j))==j for j in range(v))
     ranks.append(t)
    assert sorted(ranks)==list(range(1,len(fixed)+1))
   tests+=1
  if m:
   for j in range(1,v+1):
    assert counts[j]==sum(t for r,t in previous.items() if r>=j)
    assert counts[j]==C(m+v-j-1,m-1)
   for k in range(1,v):
    assert sum(max(0,t-k)*a for t,a in counts.items())==C(m+v-k,v-k-1)
    roles+=1
  previous=counts
 return tests,roles
def sample():
 rows=[];rng=random.Random(7411402)
 for v,M in [(3,6),(4,7),(5,9),(6,9),(9,5),(12,4)]:
  results=[]
  for i in range(8):
   if i==0:
    select=lambda x:next(j for j,t in enumerate(x) if t)
   elif i==1:
    select=lambda x:max(range(v),key=lambda j:x[j])
   elif i==2:
    clocks=[rng.expovariate(1.) for j in range(v)]
    select=lambda x:max(range(v),key=lambda j:x[j]/clocks[j])
   else:
    arr=rng.sample(range(1,1+v*M),v*M)
    priority=[[0]+sorted(arr[j*M:(j+1)*M]) for j in range(v)]
    select=lambda x:max(range(v),key=lambda j:priority[j][x[j]])
   results.append(check(v,M,select))
  summary=dict(v=v,m=M,selectors=len(results),stars=sum(t for t,r in results),identities=sum(r for t,r in results))
  rows.append(summary)
 return rows
def exact_target_test():
 # Weighted ERSS with independent Exp(1) clocks is equivalent after the shift
 # to independent Poisson arrivals. Every fixed winner has the priority property.
 rng=random.Random(135644)
 v=5;m=6
 states=list(compositions(v,m-1))
 all_trials=0
 expected=[C(m+v-k-1,v-k-1) for k in range(1,v)]
 for _ in range(40):
  e=[rng.expovariate(1.) for i in range(v)]
  err=[0]*(v-1)
  for b in states:
   votes=[]
   for i in range(v):
    x=add(b,i)
    votes.append(max(range(v),key=lambda j:x[j]/e[j]))
   freq=sorted(Counter(votes).values(),reverse=True)
   for j in range(1,v):err[j-1]+=v-sum(freq[:j])
   all_trials+=v
  assert err==expected
 return dict(v=v,m=m,clocks=40,pairs=all_trials,misses_per_clock=expected)
def formula():
 comparisons=0
 for v in range(2,29):
  for m in (2,3,7,10,40,120):
   for k in range(1,v):
    lhs=F(C(m+v-k-1,v-k-1),v*C(m+v-2,v-1))
    rhs=F(v-1,v*m)*math.prod(F(v-j,m+v-j) for j in range(2,k+1))
    assert lhs==rhs
    d=F(1,m)
    assert d/4*(min(1,v*d)/(3*(k+1)))**(k-1)<=lhs
    comparisons+=1
 return comparisons
if __name__=='__main__':
 result=dict(stars=sample(),direct=exact_target_test(),formulas=formula())
 print(result)
 Path('consistent_check.json').write_text(json.dumps(result,indent=2))
