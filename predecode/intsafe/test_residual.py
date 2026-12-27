"""Independent finite tests for DH. No model or internet access needed."""
import numpy as np
from intsafe.residual import marginal,analyze,tv,norm
from fractions import Fraction as F
import itertools,math

def rows(n,den):
    for cuts in itertools.combinations(range(1,den+n),n-1):
        a=(0,)+cuts+(den+n,)
        yield tuple(F(b-c-1,den) for c,b in zip(a,a[1:]))

def piece(i,q,p):
    d=max(0,q[i]-p[i])
    z=tuple(max(0,a-b) for a,b in zip(p,q))
    return tuple((min(q[i],p[i]) if j==i else F(0))+(d*v/sum(z) if d else F(0)) for j,v in enumerate(z))
def dist(A,B):
    return sum(abs(a-b) for a,b in zip(A,B))/2

def run():
    count=0
    for v,n in [(2,9),(3,4),(4,2)]:
        pts=list(rows(v,n))
        for q in pts:
            for i in range(v):
                pieces=[piece(i,q,p) for p in pts]
                assert all(sum(x)==q[i] and min(x)>=0 for x in pieces)
                for a,p in enumerate(pts):
                    for b,k in enumerate(pts):
                        assert dist(pieces[a],pieces[b])<=min(q[i],dist(p,k))
                        count+=1
            for p in pts:assert tuple(map(sum,zip(*[piece(i,q,p) for i in range(v)])))==p
    print('rational checks',count)
    g=np.random.default_rng(411891)
    for it in range(5000):
        v=int(g.integers(2,27));s=int(g.integers(1,v+1))
        q0=g.dirichlet(np.full(s,.4))
        idx=g.choice(v,s,replace=False).tolist()
        q=np.zeros(v);q[idx]=q0
        K=g.dirichlet(np.full(v,.35),size=s)
        p=g.dirichlet(np.full(v,.5))
        R,acc=marginal(K,idx,q0)
        ref=np.zeros(v)
        for t,z in enumerate(idx):
            prob=min(1.,K[t,z]/q[z])
            ref[z]+=q[z]*prob
            if prob<1:
                resid=np.maximum(0,K[t]-q)
                ref+=q[z]*(1-prob)*resid/resid.sum()
        assert tv(ref,R)<1e-12
        assert tv(R,p)<=sum(min(q[z],tv(K[t],p)) for t,z in enumerate(idx))+1e-12
        if it<100:
            r=analyze(p,K,idx,q0)
            for name in ['hull','hullplus']:assert r[name]['lower']<=r[name]['upper']+1e-12
    print('real-valued checks',it+1)
    for v in range(2,67):
        for s in (v-1,v):
            for p in (np.ones(s)/s,g.dirichlet(np.ones(s))):
                q=np.zeros(v);q[:s]=p
                for eps in (0.,.001,.05,.25,1/s,1.):
                    K=np.tile(q,(s,1))
                    cash=np.minimum(eps,p)
                    receiver=v-1 if s<v else int(cash.argmin())
                    for i,c in enumerate(cash):
                        K[i,i]-=c;K[i,receiver]+=c
                    r,_=marginal(K,list(range(s)),p)
                    assert abs(tv(q,r)-(cash.sum()-(0 if s<v else cash.min())))<1e-12
    print('sharp constructions through alphabet',v)
if __name__=='__main__':run()
