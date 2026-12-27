"""Finite stars of almost identical verifier rows. Exact fractions, no LP.

The bound applies to all row rules with a given acceptance guarantee. This
test samples only a few such rules, including two useful equalities.
"""
from review_dh import Q,piece,dot
from review_dh_tests import comps
from itertools import product
from random import Random
from pathlib import Path
import json


def cases(C,m):
    return [v for v in comps(len(C),m) if all(x<=c for x,c in zip(v,C))]


def certificate(q,C,m,e,kind,rng):
    r=len(C)
    assert r>=2 and sum(q)==1 and len(q)==r and 0<m<=sum(C)
    assert all(v>e*t for v,t in zip(q,C))
    X=cases(C,m-1);V=cases(C,m)
    z0=sum(0 in v for v in V)
    xc=sum(any(i==j for i,j in zip(x,C)) for x in X)
    cnt=sum(sum(i==j for i,j in zip(x,C)) for x in X)
    # Two positive probabilities outside the proposal support.
    Y=(e*m/3,e*m*2/3)
    q=q+(Q(0),Q(0))
    table={};losses={}
    for v in V:
        z=tuple(q[i]-v[i]*e for i in range(r))+Y
        assert min(z)>0 and sum(z)==1
        H=[]
        if kind=='max':b=Q(0)
        elif kind=='direct':b=Q(1)
        elif kind=='mixture':b=Q(rng.randrange(9),100)
        elif kind=='reroute':b=Q(0)
        else:raise ValueError(kind)
        for i in range(r):
            M=piece(q,z,i)
            H.append([(1-b)*c+b*q[i]*y for c,y in zip(M,z)])
        if kind=='reroute':
            src=rng.choice([i for i in range(r) if v[i]])
            dest=rng.choice([j for j in range(r) if j!=src])
            amount=min(H[src][-1],H[dest][dest],Q(rng.randrange(4),100))
            H[src][-1]-=amount;H[src][dest]+=amount
            H[dest][-1]+=amount;H[dest][dest]-=amount
        assert all(min(row)>=0 and sum(row)==q[i] for i,row in enumerate(H))
        assert tuple(map(sum,zip(*H)))==z
        losses[v]=1-m*e-sum(H[i][i] for i in range(r))
        table[v]=[sum(row[-2:]) for row in H]
    a=max(losses.values())
    assert min(losses.values())>=0
    deviations=[]
    for x in X:
        first=next(j for j in range(r) if x[j]<C[j])
        choice=[]
        for i in range(r):
            j=i if x[i]<C[i] else first
            v=tuple(u+(k==j) for k,u in enumerate(x))
            choice.append(v)
        excess=sum(table[v][i] for i,v in enumerate(choice))-m*e
        deviations.append(excess)
    lower=(r-1)*e-a*Q(z0+xc,len(X))-e*Q(cnt,len(X))
    avg=sum(deviations)/len(X)
    assert avg>=lower
    if kind=='max':assert avg==lower
    if kind=='direct':assert max(deviations)==min(deviations)==0
    return len(V),len(X),z0,xc


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    rng=Random(27125)
    totals={k:0 for k in ('fields','states','stars','positive_bound_maximal')}
    for k in ('max','direct','mixture','reroute'):
        for h in range(1,8):
            cases0=[([2*h]*3,3*h),([h]*3,h),([h,h+1],h),([2,4,3,1],h),([1,1,1,1,1],min(5,h))]
            for j,(C,m) in enumerate(cases0):
                r=len(C)
                weights=[1]*r if j<2 else [rng.randrange(1,11) for _ in C]
                q=tuple(Q(t,sum(weights)) for t in weights)
                e=min(v/(c+1) for v,c in zip(q,C))
                nv,nx,z0,xc=certificate(q,C,m,e,k,rng)
                if j==0:
                    assert nx==3*h*(h+1) and nv==nx+1 and z0==3*(h+1) and xc==3*h
                elif j==1:
                    assert nx==h*(h+1)//2 and z0==3*h and xc==0
                totals['fields']+=1;totals['states']+=nv;totals['stars']+=nx
                totals['positive_bound_maximal']+=int(k=='max' and m<sum(C))
    print(totals)
    Path('review_dh_grid.json').write_text(json.dumps(totals,indent=2,sort_keys=True)+'\n')
