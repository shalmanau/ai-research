"""Brute-force tests independent of all PI code. Run from this directory."""
from collections import Counter
from itertools import product,combinations_with_replacement
from fractions import Fraction
from pathlib import Path
import math,json
import numpy as np
from scipy.optimize import linprog
from core import arrays,cumulative,encode,feasible,interval,empirical,rounded,witness,objective

SEED=20261227
rng=np.random.default_rng(SEED)
stats=Counter()


def triggers(x,k):
    n=x.shape[1]-k+1
    w=np.stack([x[:,i:i+k].min(1) for i in range(n)],axis=1)
    v=w[:,:-1]*w[:,1:]
    return np.concatenate([w,v],axis=1)


def all_triggers(n,k,full=False):
    a=triggers(np.array(list(product([0,1],repeat=n+k-1))),k)
    return a if full else np.unique(a,axis=0)


def lp():
    worst=0.
    for h in range(1,9):
        for k in range(1,h+1):
            n=h-k+1
            q=all_triggers(n,k,True)
            a=np.vstack((np.ones(len(q)),q.T))
            for trial in range(3):
                weights=rng.integers(0,20,size=len(q))
                if trial<2:
                    weights[:]=0
                    weights[rng.integers(len(q),size=10)]=rng.integers(1,7,size=10)
                if weights.sum()==0:weights[0]=1
                counts=weights@q;total=int(weights.sum());rhs=np.r_[1.,counts/total]
                s,e=cumulative(counts[:n].tolist(),counts[n:].tolist())
                assert feasible(s,e,k,total)
                stats['lp_laws']+=1
                for l in range(n):
                    for r in range(l,n):
                        cost=q[:,l:r+1].max(1)
                        target=np.array(interval(s,e,k,total,l,r))/total
                        mask=np.r_[0,np.arange(1+l,2+r),np.arange(1+n+l,1+n+r)]
                        sets=[np.arange(len(rhs))]
                        if len(mask)!=len(rhs):sets.append(mask)
                        for idx in sets:
                            for sign,bound in zip([1,-1],target):
                                sol=linprog(sign*cost,A_eq=a[idx],b_eq=rhs[idx],method='highs')
                                assert sol.success
                                err=abs(sign*sol.fun-bound)
                                assert err<1.e-8,(n,k,l,r,bound,sign*sol.fun)
                                stats['lp_objectives']+=1;worst=max(worst,err)
                        stats['lp_subhorizons']+=1
    stats['lp_worst']=worst


def laws(n,k,m):
    q=all_triggers(n,k)
    truth=q[:,:n].max(1)
    rows=np.asarray(list(combinations_with_replacement(range(len(q)),m)),int)
    return q[rows].sum(1),truth[rows].sum(1)


def bands():
    for m in [1,2,3,4]:
        for n in range(1,{1:7,2:7,3:5,4:4}[m]+1):
            for k in range(1,5):
                mat,y=laws(n,k,m)
                for t in range(35):
                    if t%2:
                        center=2*mat[rng.integers(len(mat))]
                        if t%4==1:center[:]=rng.integers(0,2*m+1,size=center.shape)
                        lo=np.maximum(0,center-rng.integers(m+1,size=center.shape))
                        hi=np.minimum(2*m,center+rng.integers(m+1,size=center.shape))
                    else:
                        a=rng.integers(0,2*m+1,size=(2,2*n-1))
                        lo,hi=a.min(0),a.max(0)
                    intervals=[(Fraction(int(u),2),Fraction(int(v),2)) for u,v in zip(lo,hi)]
                    ok=((2*mat>=lo)&(2*mat<=hi)).all(1)
                    out=empirical(k,m,intervals[:n],intervals[n:])
                    assert (out is not None)==bool(ok.any())
                    stats['band_cases']+=1
                    if out is None:continue
                    target=(int(y[ok].min()),int(y[ok].max()))
                    assert out[0]==target
                    for histories,val in zip(out[1:],target):
                        z=triggers(np.asarray(histories),k)
                        assert len(histories)==m
                        assert z[:,:n].max(1).sum()==val
                        obs=2*z.sum(0)
                        assert ((lo<=obs)&(obs<=hi)).all()
                        stats['band_witnesses']+=1
                    stats['band_feasible']+=1


def quantization():
    for r in [2,3,4]:
        for n in range(1,{2:7,3:5,4:4}[r]+1):
            for k in [1,2,3,5]:
                mat,_=laws(n,k,r)
                # Independent full enumeration of releases, excluding duplicated observation vectors.
                releases=np.unique(mat,axis=0)
                allvals=[]
                for z in releases:
                    a,b=cumulative(z[:n].tolist(),z[n:].tolist())
                    allvals.append(objective(a,b,k,r,False))
                allvals=np.array(allvals)
                for only in (False,True):
                    s,e,c=witness(n,r,k,only)
                    target=objective(s,e,k,r,only)
                    values=allvals[:,2*n-1:] if only else allvals
                    denominator=c.denominator
                    assert all((v*denominator)%1==0 for v in target)
                    exact=np.abs(values*denominator-np.asarray([int(v*denominator) for v in target])).max(1).min()
                    assert exact==c.numerator,(r,n,k,only,exact,c)
                    stats['lower_examples']+=1
                    stats['quantization_comparisons']+=len(values)
                    check(s,e,k,r,only,c)
                # Independent random rational laws including fractional empirical scales.
                q=all_triggers(n,k)
                for _ in range(12):
                    ids=rng.integers(len(q),size=int(rng.integers(2,44)))
                    z=[Fraction(int(x)*r,len(ids)) for x in q[ids].sum(0)]
                    s,e=cumulative(z[:n],z[n:])
                    for only in (False,True):check(s,e,k,r,only,witness(n,r,k,only)[2])


def check(s,e,k,r,only,c):
    a,b=rounded(s,e,k,r,only)
    original=objective(s,e,k,r,only);release=objective(a,b,k,r,only)
    loss=max(abs(x-y) for x,y in zip(original,release))
    assert loss<=c,(s,e,k,r,only,loss,c)
    strings=encode(a,b,k,r)
    values=triggers(np.array(strings),k).sum(0).tolist()
    assert values==sum(arrays(a,b),[])
    stats['roundings']+=1


if __name__=='__main__':
    for op in (bands,quantization,lp):
        op()
        print(op.__name__,dict(stats),flush=True)
    stats['seed']=SEED
    Path('checks.json').write_text(json.dumps(dict(stats),indent=2,sort_keys=True)+'\n')
