"""Independent finite-alphabet, list and mask checks."""
from guard.race_bound import *
from functools import lru_cache
import random,collections
import numpy as np
from guard.race import gls

def masses(v,t):
    # All probability vectors with denominator t.
    for cuts in itertools.combinations(range(t+v-1),v-1):
        a=(-1,)+cuts+(t+v-1,)
        yield tuple(F(j-i-1,t) for i,j in zip(a,a[1:]))

def integrate(p,q):
    # Independent Laplace expansion of Pr(exactly S competitors before target).
    n=len(p);out=[0]*(n+1)
    for i,prob in enumerate(p):
        if not prob:continue
        if not q[i]:out[0]+=prob;continue
        c=[s*prob/q[i]-t for j,(t,s) in enumerate(zip(p,q)) if s*prob>t*q[i]]
        allc=sum(c)
        # Given t, probability generating function equals product
        # of z + (1-z)*exp(-c*t). Expand then integrate against exp(-t).
        m=len(c)
        for mask in range(1<<m):
            u=mask.bit_count()
            mass=prob/(1+sum(c[j] for j in range(m) if mask>>j&1))
            for l in range(u+1):
                out[1+m-u+l]+=mass*math.comb(u,l)*(-1)**l
    return out
def numeric():
    n=cells=matched=0
    for v,t in [(2,9),(3,7),(4,5),(5,3),(6,2)]:
        universe=list(masses(v,t))
        for p,q in itertools.product(universe,repeat=2):
            freq=exact_rank(p,q)
            assert freq==integrate(p,q) and sum(freq)==1
            d=dv(p,q)
            for k in range(1,v+2):
                correct=sum(freq[1:k+1])
                assert correct>=finite(d,k,v)>=cdf(d,k)
                assert correct>=geometric(p,q,k)>=cdf(d,k)
                cells+=1
                matched+=int(correct==finite(d,k,v))
            n+=1
    print('rational distribution pairs',n,'K tests',cells,'equalities finite',matched,flush=True)
    total=0
    for v in range(2,12):
        for d in (F(0),F(1,37),F(1,3),F(4,5),F(83,89),F(1)):
            p=[1-d,d]+[0]*(v-2)
            q=[F(1),0] if v==2 else [1-d,0]+[d/(v-2)]*(v-2)
            freq=exact_rank(p,q)
            for k in range(1,v+2):
                assert sum(freq[1:k+1])==finite(d,k,v)
                total+=1
    print('sharp constructions by size and K',total,flush=True)
    rng=np.random.default_rng(20261227)
    tested=0
    for i in range(2200):
        v=int(rng.integers(2,10))
        scale=float(10**rng.uniform(-1.7,1.3))
        p=rng.dirichlet(np.full(v,scale))
        q=rng.dirichlet(np.full(v,scale))
        if i%2==0:q=(p+q)/2
        a=np.array(exact_rank(p,q))
        b=np.array(integrate(p,q))
        assert np.allclose(a,b,rtol=0,atol=2e-10) and abs(sum(a)-1)<1.e-10
        d=dv(p,q)
        for k in range(1,v+1):
            assert sum(a[1:k+1])+1.e-10>=max(geometric(p,q,k),finite(d,k,v))
            tested+=1
    print('random continuous cases',2200,'K tests',tested,flush=True)

@lru_cache(maxsize=None)
def shapes(n):
    if n==0:return ((),)
    # Ordered planar rooted trees of n edges, independent of the objective.
    return tuple((left,)+right for j in range(n) for left in shapes(j) for right in shapes(n-1-j))
@lru_cache(maxsize=None)
def height(tree):return 1+max((height(t) for t in tree),default=-1)
def masks():
    count=answers=nested=0
    for d in [F(0),F(1,10),F(1,4),F(1,3),F(1,2),F(3,4),F(9,10),F(1)]:
        @lru_cache(maxsize=None)
        def val(s):
            # Sorted continuation values, with CDF increments calculated by difference.
            z=sorted([val(t)+1 for t in s],reverse=True)
            return sum((cdf(d,i+1)-cdf(d,i))*x for i,x in enumerate(z))
        for n in range(1,11):
            assert len(shapes(n))==math.comb(2*n,n)//(n+1)
            opt=collections.defaultdict(int)
            for shape in shapes(n):
                h=height(shape);opt[h]=max(opt[h],val(shape));count+=1
            for depth in range(1,n+1):
                assert max(t for h,t in opt.items() if h<=depth)==value(n,d,depth)
                answers+=1
        for depth in (1,3,7,16,96):
            words=set()
            for word,z in mask(96,d,depth):
                assert (len(word)<2 or word[:-1] in words and word[1:] in words)
                assert word not in words
                for j,a in enumerate(word):
                    if a>1:assert word[:j]+(a-1,)+word[j+1:] in words
                words.add(word);nested+=1
    print('scored masks',count,'independent optima',answers,'nested paths',nested,flush=True)



def hidden():
    # Exhaust every target choice function and solve for the best inside-list
    # response for each one. The no-output event is included with mass zero.
    total=0
    for v in range(1,5):
        seq=list(range(v))
        subs=[a for k in range(1,v+1) for a in itertools.combinations(seq,k)]
        for hit,den in ((1,2),(2,3),(1,4)):
            probs=[hit**len(a)*(den-hit)**(v-len(a)) for a in subs]
            def response(f):
                m=[0]*v
                for a,p in zip(f,probs):m[a]+=p
                byk=[0]*v
                for b,w in zip(subs,probs):
                    z=sorted([m[j] for j in b],reverse=True);s=0
                    for k in range(v):
                        if k<len(z):s+=z[k]
                        byk[k]+=s*w
                return byk
            best=response(tuple(a[0] for a in subs))
            for f in itertools.product(*subs):
                x=response(f)
                assert all(i<=j for i,j in zip(x,best))
                total+=1
    print('exhaustive finite choice maps including all K',total,flush=True)
def simulate():
    # Actual with-replacement arrival queue vs geometric expression and direct list.
    rng=np.random.default_rng(7835211)
    n=75_000
    for p,q in [([.48,.21,.17,.12,.02],[.26,.28,.14,.08,.24]),
                ([.5,.1,.1,.1,.1,.1],[.03,.82,.08,.03,.02,.02]),
                ([.1]*10,[.09]*9+[.19])]:
        p=np.array(p);q=np.array(q)
        e=rng.standard_exponential((n,len(p)))
        label=(e/p).argmin(1);order=(e/q).argsort(1)
        fresh=e/q
        poisson=fresh.copy()
        ids=np.arange(n)
        have=np.zeros(n,bool);unique=np.zeros(n,bool)
        t=fresh[ids,label]
        rates=np.maximum(0,t[:,None]*q-e)
        rates[ids,label]=0.
        simulated=1+(fresh<t[:,None]).sum(1)+rng.poisson(rates.sum(1))
        y=exact_rank(p,q)
        for k in range(1,len(q)+1):
            cand=poisson.argmin(1)
            have|=cand==label
            unique|=order[:,k-1]==label
            assert np.all(~have|unique)
            assert abs(have.mean()-geometric(p,q,k))<.007
            assert abs((simulated<=k).mean()-geometric(p,q,k))<.007
            assert abs(unique.mean()-sum(y[1:k+1]))<.007
            poisson[ids,cand]+=rng.standard_exponential(n)/q[cand]
        assert abs(np.bincount(label,minlength=len(p))/n-p).max()<.008
    z=np.array([.14,.11,.5,.25])
    # GLS marginal and independence checks.
    sample=np.array([gls('test',i,rng.standard_exponential(4),z) for i in range(12000)])
    assert abs(np.bincount(sample.ravel())/sample.size-z).max()<.012
    obs=np.bincount(sample[:,0]*4+sample[:,3],minlength=16).reshape(4,4)/len(sample)
    assert abs(obs-z[:,None]*z[None,:]).max()<.015
    print('explicit Poisson queue and direct shared race',3*n,'simultaneous GLS audit',len(sample),flush=True)
if __name__=='__main__':
    numeric()
    hidden()
    masks()
    simulate()
