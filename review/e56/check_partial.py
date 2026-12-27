"""Independent finite searches for the same-horizon partial-release extension."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import floor
from pathlib import Path
import json
import numpy as np
from core import feasible,interval,potential,objective,arrays,cumulative,witness
from check import all_triggers,laws
from one_missing import construction,search

SEED=27122026
rng=np.random.default_rng(SEED)
stats=Counter()


def factor(n,k,r,missing):
    if not missing:return 1-Fraction(1,2*n)
    if len(missing)==1:
        t=missing[0]
        if (r>=3 or t in (0,n-2) or (k==1 and t in (1,n-3)) or
                (n,k,t)==(4,2,1)):
            return 1-Fraction(1,2*n-1)
    return 1-Fraction(1,2*n-2)


def tight(n,k,r,missing):
    d=factor(n,k,r,missing);h=1-d
    if not missing:return witness(n,r,k,False)[:2]
    if h==Fraction(1,2*n-2):return witness(n,r,k,True)[:2]
    t=missing[0]
    if r>=3 or t in (0,n-2):
        w=[1+h]*n;v=[1-h]*(n-1);v[t]=0
        if t==0:w[0]=h
        elif t==n-2:w[-1]=h
        return cumulative(w,v)
    if k==1:
        s=[0,1-h,1+h]+[2+(2*i-2)*h for i in range(2,n)]
        e=[0,1-2*h,1+h]+[1+(2*i-1)*h for i in range(2,n-1)]+[s[-1]]
        if t==1:return s,e
        return [s[-1]-v for v in reversed(e)],[s[-1]-v for v in reversed(s)]
    assert (n,k,t)==(4,2,1)
    return [Fraction(x,7) for x in [0,6,8,11,16]],[Fraction(x,7) for x in [0,5,8,10,16]]


def targets(s,e,k,r,missing):
    return [v for i,v in enumerate(arrays(s,e)[1]) if i not in missing]+objective(s,e,k,r,True)


def release(s,e,k,r,missing,d):
    n=len(s)-1;assert feasible(s,e,k,r)
    S=[0]+list(range(1,n+1));E=[0]+list(range(n+1,2*n))+[n]
    arcs=[]
    def measured(u,v,c):
        arcs.append((u,v,floor(c+d)));arcs.append((v,u,floor(-c+d)))
    for i in range(1,n+1):
        arcs.extend([(S[i],S[i-1],0),(E[i],E[i-1],0),(S[i],E[i],0),(E[max(i-k-1,0)],S[i],r)])
        if i<n and i-1 not in missing:measured(E[i],S[i],s[i]-e[i])
        for j in range(i):
            z=s[i]-e[j]
            if z>=r:arcs.append((S[i],E[j],-r))
            else:measured(E[j],S[i],z)
    z=potential(2*n,arcs,0)
    if z is None:return
    a=[z[i] for i in S];b=[z[i] for i in E]
    assert feasible(a,b,k,r)
    diff=max(abs(v-u) for u,v in zip(targets(s,e,k,r,missing),targets(a,b,k,r,missing)))
    assert diff<=d
    return diff


def exact():
    for r in [2,3,4]:
        for n in range(1,{2:6,3:5,4:4}[r]+1):
            for k in [1,2,3,5,8]:
                mat,_=laws(n,k,r)
                bank=np.unique(mat,axis=0)
                allvals=np.array([objective(*cumulative(z[:n].tolist(),z[n:].tolist()),k,r,True) for z in bank])
                q=all_triggers(n,k)
                for binary in product([False,True],repeat=n-1):
                    omit=[i for i,x in enumerate(binary) if x]
                    take=[n+i for i,x in enumerate(binary) if not x]
                    s,e=tight(n,k,r,omit)
                    d=factor(n,k,r,omit)
                    x=targets(s,e,k,r,omit);m=d.denominator
                    assert all((u*m)%1==0 for u in x)
                    vals=np.concatenate((bank[:,take],allvals),axis=1)
                    error=np.abs(m*vals-np.array([int(m*u) for u in x])).max(1).min()
                    assert error==d.numerator,(r,n,k,omit,error,d)
                    assert release(s,e,k,r,omit,d)==d
                    assert release(s,e,k,r,omit,d-Fraction(1,100000)) is None
                    stats['witnesses']+=1;stats['release_comparisons']+=len(vals)
                    for _ in range(3):
                        positions=rng.integers(len(q),size=int(rng.integers(2,34)))
                        z=[Fraction(r*int(t),len(positions)) for t in q[positions].sum(0)]
                        a,b=cumulative(z[:n],z[n:])
                        assert release(a,b,k,r,omit,d) is not None
                        stats['random_targets']+=1


def signs():
    for n in range(4,13):
        for k in sorted({1,2,3,n-1}):
            for t in range(1,n-2):
                count=0
                for vals in product([False,True],repeat=n-2):
                    order=vals[:t]+(True,)+vals[t:]
                    z=construction(n,k,t,order)
                    if z is not None:
                        s,e=z
                        assert release(s,e,k,2,[t],1-Fraction(1,2*n-2)) is None
                        count+=1
                    stats['orientations']+=1
                expected=factor(n,k,2,[t])==1-Fraction(1,2*n-1)
                assert bool(count)==bool(expected),(n,k,t,count,expected)
                stats['orientation_cases']+=1
                stats['feasible_orientations']+=count


if __name__=='__main__':
    for op in [exact,signs]:
        op();print(op.__name__,dict(stats),flush=True)
    stats['seed']=SEED
    Path('partial_checks.json').write_text(json.dumps(dict(stats),indent=2,sort_keys=True)+'\n')
