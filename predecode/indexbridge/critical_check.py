"""Finite two-list lower bound checks. Python >= 3.10, no dependencies."""
from collections import Counter
import itertools,json,math,random
from pathlib import Path
from fractions import Fraction as F

def compositions(v,m):
 if v==1:
  yield (m,)
  return
 for a in range(m+1):
  for b in compositions(v-1,m-a):yield (a,)+b
def shift(x,i,a):
 return x[:i]+(x[i]+a,)+x[i+1:]
def supp(x):return [i for i,a in enumerate(x) if a]
def euler(y):
 fixed=sum(i==j for i,j in y.items())
 cycles=sum(i<j and y[j]==i for i,j in y.items())
 return 1-fixed+math.comb(fixed,2)-cycles
def neighbors(v,m,sign,f):
 return {z:{i:f[shift(z,i,sign)] for i in (range(v) if sign>0 else supp(z))}
         for z in compositions(v,m-sign)}
def candidate(y,v,randomize,rng):
 return set(rng.sample(range(v),2)) if randomize else {i for i,_ in Counter(y.values()).most_common(2)}
def missed(g,L):
 return {(z,i) for z,y in g.items() for i,c in y.items() if c not in L[z]}
def charges(sign,v,m,g,L,x,d,M,N):
 # Integer units per pair. For an upper center b, use weights b_k/(M-1).
 # For a lower center r use 1/V. res below is the corresponding denominator.
 res=m-1 if sign==1 else v
 cross=Counter();same=Counter();debt=0;free=0
 for z,y in g.items():
  Fz=[i for i,j in y.items() if i==j]
  t=len(Fz);pairs=list(itertools.combinations(Fz,2))
  debt+=max(0,len(pairs)-2*t)
  if len(pairs)<=2*t:continue
  for k in (supp(z) if sign==1 else range(v)):
   coeff=z[k] if sign==1 else 1
   uncharged=0
   for i,j in pairs:
    r=shift(shift(z,i,sign),j,sign)
    assert x[r][i]==j and x[r][j]==i
    if i not in d[r]:
     cross[r,j]+=coeff
     continue
    if j not in d[r]:
     cross[r,i]+=coeff
     continue
    a=x[r][k]
    if a not in (i,j):
     cross[r,k]+=coeff
     continue
    b=i+j-a
    s=shift(shift(z,b,sign),k,-sign)
    assert g[s][a]==a and g[s][k]==b
    if a not in L[s]:
     same[s,a]+=coeff
    else:uncharged+=1
   free+=uncharged
   assert uncharged<=2*t
 assert set(cross)<=N and set(same)<=M
 assert max(cross.values(),default=0)<=2*res
 assert max(same.values(),default=0)<=res+(v if sign==1 else 0)
 assert debt*res<=sum(cross.values())+sum(same.values())
 return dict(debt=debt,free=free,max_cross=max(cross.values(),default=0),max_same=max(same.values(),default=0),denominator=res)
def one(v,m,f,rng,randomize=False):
 up=neighbors(v,m,1,f);down=neighbors(v,m,-1,f)
 L={z:candidate(y,v,randomize,rng) for z,y in up.items()}
 R={z:candidate(y,v,randomize,rng) for z,y in down.items()}
 a=missed(up,L);b=missed(down,R);A=len(a);B=len(b)
 total=sum(map(len,up.values()))+sum(map(len,down.values()))
 assert total==v*(math.comb(m+v-2,v-1)+math.comb(m+v-1,v-1))
 lhs=sum(map(euler,up.values()));rhs=sum(map(euler,down.values()))
 assert lhs+rhs==math.comb(m+v-2,v-3)
 def excess(graph):
  return sum(max(0,len(set(y.values()))-2) for y in graph.values())
 ca,cb=excess(up),excess(down)
 assert lhs*(m-1)<=((5*(m-1)+v)*ca+2*(m-1)*cb)
 assert rhs<=5*cb+2*ca
 if m>=v+1:assert lhs+rhs<=8*(ca+cb)
 if all(f[p]==supp(p)[0] for p in f):
  assert ca==math.comb(m+v-3,v-3) and cb==0
 assert lhs*(m-1)<=((5*(m-1)+v)*A+2*(m-1)*B)
 assert rhs<=5*B+2*A
 assert (lhs+rhs)*(m-1)<=(7*(m-1)+v)*(A+B)
 if m>=v+1:assert lhs+rhs<=8*(A+B)
 high=charges(1,v,m,up,L,down,R,a,b)
 low=charges(-1,v,m,down,R,up,L,b,a)
 return (A+B,total,high['debt'],low['debt'])
def sample(v,m,trials,seed):
 rng=random.Random(seed)
 pp=list(compositions(v,m))
 cases=[]
 if trials=='all':
  for assignment in itertools.product(*(supp(p) for p in pp)):
   cases.append(one(v,m,dict(zip(pp,assignment)),rng))
 else:
  base=next(z for z in compositions(v,m-1) if min(z)>0)
  pivot=next(z for z in compositions(v,m+1) if min(z)>1) if m+1>=2*v else None
  for i in range(trials):
   f={p:rng.choice(supp(p)) for p in pp}
   if i%4==0:f={p:supp(p)[0] for p in pp}
   if i%4==1:f={p:supp(p)[-1] for p in pp}
   if i%4==2:
    for j in range(v):f[shift(base,j,1)]=j
   if i%4==3 and pivot:
    for j in range(v):f[shift(pivot,j,-1)]=j
   cases.append(one(v,m,f,rng,i%3==2))
 minimal=min(cases)
 return dict(v=v,m=m,exhaustive=trials=='all',assignments=len(cases),pairs_per_assignment=minimal[1],
             smallest_misses=minimal[0],degree=math.comb(m+v-2,v-3),
             upper_charges=sum(c[2] for c in cases),lower_charges=sum(c[3] for c in cases))
def rare():
 tests=0
 for v in range(3,10):
  for i in range(1,v-1):
   d=F(1,v-1)
   for support in itertools.combinations(range(1,v),i):
    outcomes=[j if j in support else 0 for j in range(1,v)]
    assert all(t in (0,j) for j,t in enumerate(outcomes,1))
    assert all(F(outcomes.count(j),v-1)==(d if j in support else 0) for j in range(1,v))
    assert F(outcomes.count(0),v-1)==1-i*d
    tests+=1
 return tests
if __name__=='__main__':
 result=dict(rare=rare(),stars=[])
 for pair in [(3,2,'all'),(3,3,'all'),(3,4,'all'),(4,2,'all'),(4,5,8),(5,6,8),(6,7,8),(6,11,4)]:
  row=sample(*pair,seed=824111);print(row,flush=True)
  result['stars'].append(row)
 Path('critical_check.json').write_text(json.dumps(result,indent=2))
