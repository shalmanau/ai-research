"""Dual, primal and direct-clock checks. Standard Python library only."""
import itertools,math,random,json
from pathlib import Path
from fractions import Fraction as F
from contamination import risk,choose
def per_mask(n,b,d):
 if d==1:return F(int(b==n))
 # Inclusion-exclusion, separately for each ordered active mask.
 lam=d/(1-d)
 return sum(F((-1)**i*math.comb(b,i),1)/(1+lam*(n-b+i)) for i in range(b+1))
def exact(v,k,d):
 r=risk(v,k,d);n=v-1
 total=F(0);first=F(0);other=F(0);flat_bound=F(0);spike_bound=F(0)
 for mask in itertools.product((0,1),repeat=n):
  b=sum(mask)
  prob=per_mask(n,b,d)
  assert prob>=0
  total+=prob
  # The target always emits J=0 for the boost 0. For every other boost
  # the target emits the chosen token exactly on its active event.
  votes=[0]+[(j+1)*x for j,x in enumerate(mask)]
  lists=list(itertools.combinations(range(v),k))
  flat_bound+=prob*F(min(sum(x not in L for x in votes) for L in lists),v)
  spike_bound+=prob*F(min(sum(x not in L for x in votes[1:]) for L in lists),n)
  a=r['drop'] if b==n else F(0)
  first+=prob*a
  # A fixed second token, with exactly integrated uniform tie mixing.
  if not mask[0]:
   other+=prob*a
  else:
   other+=prob*((1-a)*F(max(0,b-k+1),b)+a*F(max(0,b-k),b))
 assert total==1
 assert (flat_bound,spike_bound)==(r['uniform'],r['other'])
 assert max(first,other)==max(flat_bound,spike_bound)==r['minimax']
 return 2*2**n*math.comb(v,k)
def samples(q,k,d,seed,trials=30000):
 n=len(q)
 r=risk(n,k,d);a=float(r['drop'])
 rng=random.Random(seed);stats=[0]*n
 for _ in range(trials):
  e=[rng.expovariate(1.) for j in q]
  L=choose(q,e,k,d,a,rng)
  assert len(L)<=k and len(L)==len(set(L))
  for i in range(n):
   target=max(range(n),key=lambda j:((1-d)*q[j]+d*(i==j))/e[j])
   stats[i]+=int(target not in L)
 err_j=float(r['drop']*r['all_active'])
 err_i=float((r['excess']-r['drop']*r['all_active'])/(n-1))
 expected=[x*err_j+(1-x)*err_i for x in q]
 dev=max(abs(m/trials-x) for m,x in zip(stats,expected))
 assert dev<.015
 return dict(q=q,k=k,delta=d,trials=trials,expected=expected,misses=stats,worst=float(r['minimax']),max_diff=dev)
if __name__=='__main__':
 checks=0;counts=0
 for v in range(2,8):
  for k in range(1,v):
   for d in (F(0),F(1,20),F(1,3),F(1,2),F(4,5),F(1)):
    checks+=exact(v,k,d);counts+=1
 examples=[samples(q,k,d,721041+j) for j,(q,k,d) in enumerate((
   ([1.,0.,0.,0.],2,.2),([.25]*4,2,.2),([.63,.32,.04,.01],2,.2),
   ([1.,0.,0.,0.],2,.8),([.25]*4,3,.8),([.63,.32,.04,.01],2,.8)))]
 print(counts,checks,max(a['max_diff'] for a in examples))
 Path('contamination_check.json').write_text(json.dumps(dict(games=counts,list_costs=checks,examples=examples),indent=2))
