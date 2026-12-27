"""Small exact checks for finite.md, including the nominal-first hybrid.

No imports from guard. Python 3 standard library only.
"""
import json,math,random,itertools,functools
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
C=math.comb
Z=F(0); O=F(1)
def laws(n,g):
 if n==1:yield (g,);return
 for a in range(g+1):
  for b in laws(n-1,g-a):yield (a,)+b
def h(k,m,d):
 if k>m:return Z
 return math.prod((d*(m-t))/(m+d*(m-t)) for t in range(k))
def density(rates):
 """Exact count distribution before the independent Exp(1) stop.

 Conditional on the stop time t, count the Bernoulli variables with
 probabilities 1-exp(-r*t) by expanding a probability generating function.
 Then integrate t termwise.
 """
 n=len(rates)
 ans=[Z]*(n+1)
 for bits in itertools.product((0,1),repeat=n):
  # choose z or (1-z)*exp(-r*t) in each factor
  a=sum(bits);b=n-a
  val=O/(1+sum(r for r,x in zip(rates,bits) if not x))
  for j in range(b+1):ans[a+j]+=(-1)**j*C(b,j)*val
 assert sum(ans)==1 and min(ans)>=0
 return ans
def nominal_and_extra(p,q,i,d):
 """Given target i, jointly integrate the first nominal winner j != i
 and all other smooth competitors, excluding j. Output the law of (1+count)
 on the nominal miss event. Index 0 is the nominal hit probability.
 """
 n=len(p);out=[Z]*n
 smooth=[max(Z,p[i]*(y+d)/(q[i]+d)-x) for x,y in zip(p,q)]
 end=p[i]/q[i] if q[i] else None
 for j in range(n):
  if i==j or not q[j]:continue
  start=p[j]/q[j]
  if end is not None and end<=start:continue
  rest=[l for l in range(n) if l not in (i,j)]
  cuts={start}
  for l in rest:
   if q[l]:
    cuts.update((p[l]/q[l],(p[l]+smooth[l])/q[l]))
  cuts=sorted(c for c in cuts if c>=start and (end is None or c<end))+[end]
  for a,b in zip(cuts,cuts[1:]):
   # For r = (nominal winner time)/(target time), all exponents
   # are affine in r between these two breakpoints.
   mid=(a+b)/2 if b is not None else a+1
   for bits in itertools.product((0,1),repeat=len(rest)):
    slope=q[j];intercept=1-p[j]
    for l,extra in zip(rest,bits):
     floor=Z if extra else smooth[l]
     if mid*q[l]-p[l]>floor:slope+=q[l];intercept-=p[l]
     else:intercept+=floor
    # Integral of q_j/(intercept+slope*r)^2 over [a,b].
    value=q[j]/slope*(O/(intercept+slope*a)-(Z if b is None else O/(intercept+slope*b)))
    used=sum(bits);free=len(rest)-used
    for v in range(free+1):out[1+used+v]+=(-1)**v*C(free,v)*value
 if q[i]:
  intensity=sum(max(Z,p[i]*y/q[i]-x) for x,y in zip(p,q))
  out[0]=O/(1+intensity)
 assert sum(out)==1 and min(out)>=0,(out,p,q,i,d)
 return out
def exact(p,q,d):
 n=len(p);mix=[Z]*n;sm=[Z]*n
 for i in range(n):
  if not p[i]:continue
  rates=[max(Z,p[i]*(q[j]+d)/(q[i]+d)-p[j]) for j in range(n) if j!=i]
  for j,x in enumerate(density(rates)):sm[j]+=p[i]*x
  for j,x in enumerate(nominal_and_extra(p,q,i,d)):mix[j]+=p[i]*x
 return [sum(sm[k:]) for k in range(1,n)],[sum(mix[k:]) for k in range(1,n)]
def enumerate_laws():
 checked=pairs=0
 worst=[Z,Z]
 for n,g in ((2,9),(3,5),(4,3)):
  distributions=[tuple(F(x,g) for x in p) for p in laws(n,g)]
  for p,q in itertools.product(distributions,repeat=2):
   tv=sum(abs(x-y) for x,y in zip(p,q))/2
   for d in sorted({tv,(1+tv)/2}):
    sm,mix=exact(p,q,d);pairs+=1
    for k in range(1,n):
     b=(1-d)/(1+d)
     smooth=h(k,n-1,n*d)
     hybrid=(n*d)**(k-1)*(1-b**k)
     assert sm[k-1]<=smooth and mix[k-1]<=hybrid
     if smooth:worst[0]=max(worst[0],sm[k-1]/smooth)
     if hybrid:worst[1]=max(worst[1],mix[k-1]/hybrid)
     checked+=1
 witnesses=0
 for n in range(2,11):
  for d in (F(0),F(1,100),F(1,5),F(3,4),F(1)):
   dist=density([n*d/(n-1)]*(n-1))
   for k in range(1,n):
    assert sum(dist[k:])==h(k,n-1,n*d)
    witnesses+=1
 return dict(pairs_with_radius=pairs,thresholds=checked,exact_smooth_witnesses=witnesses,max_ratio=list(map(str,worst)))
def simplex(k,n):
 """Sorted cumulative grid. One corner per ordered unit increment."""
 cells=[];pairs=set();vertices=set()
 for lower in itertools.combinations_with_replacement(range(n),k):
  center=tuple(2*x+1 for x in lower)
  for order in itertools.permutations(range(k)):
   x=list(lower);points=[tuple(x)]
   for j in order:
    x[j]+=1
    if j<k-1 and x[j]>x[j+1]:break
    points.append(tuple(x))
   if len(points)!=k+1:continue
   cells.append(tuple(points))
   for point in points:
    residual=(0,)+tuple(2*x-y for x,y in zip(point,center))+(0,)
    assert sum(abs(x-y) for x,y in zip(residual,residual[1:]))<=2*k
    pairs.add((center,point))
    vertices.add(point)
 assert len(pairs)==C(2*n+k-1,k)
 assert len(cells)==n**k and len(vertices)==C(n+k,k)
 return cells,pairs,sorted(vertices)
def sperner():
 rng=random.Random(74192)
 configs=calls=assignments=0;least=1<<40
 for k,n in ((1,1),(1,5),(2,2),(2,3),(3,2),(3,3),(4,3),(5,3)):
  cells,pairs,vertices=simplex(k,n)
  supports=[tuple(i for i,(l,r) in enumerate(zip((0,)+v,v+(n,))) if r>l) for v in vertices]
  if math.prod(map(len,supports))<200000:colorings=itertools.product(*supports)
  else:colorings=(tuple(rng.choice(s) for s in supports) for _ in range(60))
  configs+=1;calls+=len(pairs)
  for colors in colorings:
   ans=dict(zip(vertices,colors))
   full=sum(len({ans[v] for v in cell})==k+1 for cell in cells)
   assert full%2==1
   seen={}
   for q,p in pairs:seen.setdefault(q,Counter())[ans[p]]+=1
   # Give the list builder the best k guesses at every center.
   missed=sum(min(x.values()) for x in seen.values() if len(x)==k+1)
   assert missed>=1
   least=min(least,missed)
   assignments+=1
 return dict(grids=configs,vertex_center_pairs=calls,labelings=assignments,minimum_missed=least)
def deletion():
 trials=0
 for n in range(1,6):
  choices=[tuple(i for i in range(n+1) if i!=a) for a in range(n+1)]
  for labels in itertools.product(*choices):
   distribution=Counter(labels)
   for k in range(1,n+1):
    good=sum(sum(sorted((distribution[x] for x in b),reverse=True)[:k]) for b in choices)
    upper=n*n+1 if k==1 else n*(n+1)
    assert good<=upper
    trials+=1
 return trials
def monte():
 # A separate direct check against the piecewise analytic integration.
 rng=random.Random(720251);reported=[]
 for a,b,d in [((8,2,0),(7,0,3),F(3,10)),((25,45,25,5),(23,43,34,0),F(9,100)),((1,1,1,1,1),(1,1,1,0,2),F(1,5))]:
  p=[F(v,sum(a)) for v in a];q=[F(v,sum(b)) for v in b]
  assert sum(abs(x-y) for x,y in zip(p,q))<=2*d
  sm,mix=exact(p,q,d)
  n=len(p);total=60000;counts=[[0]*(n-1) for _ in range(2)]
  u=list(map(float,p));v=list(map(float,q));s=[float(y+d) for y in q]
  for trial in range(total):
   e=[-math.log1p(-rng.random()) for _ in u]
   i=max(range(n),key=lambda j:u[j]/e[j])
   top=max(range(n),key=lambda j:v[j]/e[j])
   order=sorted(range(n),key=lambda j:-s[j]/e[j])
   first=[top]+[j for j in order if j!=top]
   for w,row in enumerate((order,first)):
    for z in range(row.index(i)):counts[w][z]+=1
  for w,mode in enumerate(('smoothed','hybrid')):
   rates=(sm,mix)[w]
   delta=max(abs(x/total-float(y)) for x,y in zip(counts[w],rates))
   assert delta<.009, (mode,delta)
   reported.append(dict(v=n,protocol=mode,trials=total,comparison=[dict(k=i+1,exact=str(rates[i]),miss=counts[w][i]) for i in range(n-1)],max_diff=delta))
 return reported
def run():
 out=dict(laws=enumerate_laws(),simplex=sperner(),deletion_assignments=deletion(),monte_carlo=monte())
 Path('finite_check.json').write_text(json.dumps(out,indent=2))
 print(out['laws'],out['simplex'],out['deletion_assignments'])
if __name__=='__main__':run()
