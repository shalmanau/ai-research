"""Small exact checks for the DH theorems. No downloads or model files."""
from review_dh import *
from random import Random
from math import ceil,comb
from pathlib import Path
import json


def comps(n,t):
    if n==1:
        yield (t,)
    else:
        for i in range(t+1):
            for tail in comps(n-1,t-i):yield (i,*tail)


def ratio(num,den):
    return Q(num,den) if den else Q(0)


def integer_grid(n,N):
    """Compare exact support functions with an exhaustive rational simplex grid.

    All bounds in units of 1/N. Floors are never taken. The construction sends
    amounts which are multiples of 1/N when inputs have that form.
    """
    pts=list(comps(n,N))
    assert len(pts)==comb(n+N-1,N)
    masks=list(product((False,True),repeat=n))
    ds=[[sum(max(x-y,0) for x,y in zip(p,z)) for z in pts] for p in pts]
    count=0
    for q in pts:
        summary=[]
        for z in pts:
            h=[max(0,x-y) for x,y in zip(z,q)]
            D=sum(h)
            vals=[]
            for S in masks:
                a=value(h,S)
                vals.append([min(q[i],z[i])*int(S[i])+ratio(max(0,q[i]-z[i])*a,D) for i in range(n)])
            summary.append(vals)
        for k,p in enumerate(pts):
            q0=tuple(Q(x) for x in q)
            p0=tuple(Q(x) for x in p)
            for s,S in enumerate(masks):
                for i in range(n):
                    best=[Q(0)]*(N+1)
                    for b,d in enumerate(ds[k]):
                        best[d]=max(best[d],summary[b][s][i])
                    for r in range(N+1):
                        if r:best[r]=max(best[r],best[r-1])
                        expected=tv_radius_row(p0,q0,S,i,Q(r))
                        assert expected==best[r],(p,q,S,i,r,expected,best[r])
                        count+=1
    return dict(n=n,denominator=N,points=len(pts),checked_event_rows=count)


def sample(rng,n,positive=False):
    a=[rng.randrange(int(positive),12) for _ in range(n)]
    if not sum(a):a[0]=1
    return tuple(Q(v,sum(a)) for v in a)


def transfer(q,y,idx,c):
    a=list(q);a[idx]-=c;a[y]+=c
    return tuple(a)


def rational(rng,trials):
    records=dict(large_gap=0,strict_global=0,relaxed_loose=0)
    for count in range(trials):
        n=rng.randrange(2,7)
        q=sample(rng,n,rng.randrange(2));p=sample(rng,n)
        e=tuple(Q(rng.randrange(0,12),11) for _ in range(n))
        best,S,K=maximum(p,q,e)
        support=[i for i in range(n) if q[i]]
        r=lambda a:tuple(a[j] for j in support)
        relaxed=sparse_upper(r(p),r(q),r(e),len(support)<len(q))
        assert all(min(z)>=0 and sum(z)==1 for z in K)
        assert all(tv(z,p)<=a for z,a in zip(K,e))
        R=total(q,K)
        assert tv(R,p)==best and value(R,S)-value(p,S)==best
        direct=sum(map(min,q,e))
        assert best<=relaxed<=direct,(q,p,e,best,relaxed,direct)
        records['relaxed_loose']+=int(best<relaxed)
        records['strict_global']+=int(relaxed<direct)
        records['large_gap']+=int(relaxed*2<direct)
        if all(x<=y for x,y in zip(e,q)):assert best<=sum(e)-min(e)
        if count%7==0:
            dp=maximum(q,q,e)[0]
            assert dp==direct-min(map(min,q,e))
        if count%3==0:
            v=tuple(Q(rng.randint(0,20),20)*z for z in q)
            assert maximum(p,q,v)[0]<=sum(v)-min(v)
    return dict(records=trials,**records)


def hull(rng,trials):
    full=0;single=0;line=0
    for _ in range(trials):
        n=rng.randrange(2,8)
        q=sample(rng,n,True)
        rows=[sample(rng,n) for k in range(n)]
        R=total(q,rows)
        bound=hull_upper(q,rows)
        f=[Q(rng.randrange(10),9) for k in range(n)]
        i,j=closest_comparison(q,rows,f)
        gap=dot(f,R)-max(dot(f,x) for x in rows)
        assert gap<=bound
        if j is not None:
            own=piece(q,rows[j],j);alternate=piece(q,rows[i],j)
            assert dot(f,own)<=dot(f,alternate)
            full+=1
        else:
            assert dot(f,R)<=dot(f,rows[i]);single+=1
        if n==2:
            assert min(z[0] for z in rows)<=R[0]<=max(z[0] for z in rows)
            line+=1
        d=Q(rng.randrange(1,11),10)*min(q)
        y=rng.randrange(n)
        K=[transfer(q,y,k,d) if k!=y else q for k in range(n)]
        v=total(q,K)
        assert v[y]-max(z[y] for z in K)==(n-2)*d==hull_upper(q,K)
        qs=q+(Q(0),);D=Q(rng.randrange(1,20),19)
        ks=[transfer(qs,n,k,min(q[k],D)) for k in range(n)]+[qs]
        v=total(qs,ks)
        assert v[-1]-max(z[-1] for z in ks)==hull_upper(qs,ks)
    return dict(checked_full=trials,checked_sparse=trials,first_case=full,no_index=single,binary=line)


def local(rng,trials):
    checks=0;zero=0
    for _ in range(trials):
        n=rng.randrange(3,8)
        q=sample(rng,n,True)
        p=sample(rng,n)
        i=rng.randrange(n)
        eta=Q(rng.randrange(1,13),12)
        h=Q(rng.randint(0,11),11)
        def row(i,z):
            c=piece(q,z,i)
            return tuple(h*x+(1-h)*q[i]*y for x,y in zip(c,z))
        d=tv(row(i,p),tuple(q[i]*x for x in p))
        lower,x,y,f=incompatible(p,q,i,row,eta)
        allrows=[row(j,y if j==i else x) for j in range(n)]
        combined=tuple(map(sum,zip(*allrows)))
        assert min(f)>=0 and max(f)<=1
        assert tv(x,y)<=eta and dot(f,x)==dot(f,y)
        assert dot(f,combined)-dot(f,x)==lower
        assert lower*ceil(1/eta)>=d*(1 if min(p)==0 else Q(n-2,n-1))
        checks+=int(d>0);zero+=int(d==0)
    return dict(trials=trials,strict_witnesses=checks,zero=zero)


def tradeoff(rng):
    cases=0
    for n in range(3,12):
        for outside in (False,True):
            q=sample(rng,n-outside,True)+((Q(0),) if outside else ())
            y=n-1;s=n-1
            d=min(q[:-1])*Q(2,3)
            for f in (Q(0),Q(1,4),Q(s-1,s),Q(1)):
                a=d*f
                cyc=min(a,Q(s-1,s)*d)
                rows=[transfer(q,y,k,d) for k in range(s)]
                assert all(z[y]==q[y]+d for z in rows)
                Fs=[]
                for k,z in enumerate(rows):
                    table=[list(piece(q,z,h)) for h in range(n)]
                    other=(k+1)%s
                    table[k][y]-=cyc;table[k][other]+=cyc
                    table[other][other]-=cyc;table[other][y]+=cyc
                    assert min(map(min,table))>=0
                    assert list(map(sum,table))==list(q)
                    assert tuple(map(sum,zip(*table)))==z
                    assert 1-tv(q,z)-sum(table[i][i] for i in range(n))==cyc
                    Fs.append(table)
                R=tuple(map(sum,zip(*(Fs[k if k<s else 0][k] for k in range(n)))))
                Y=tuple(sum(v)/s for v in zip(*rows))
                assert tv(R,Y)==R[y]-Y[y]==max(0,(s-1)*d-s*a)
                cases+=1
    return cases


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    rng=Random(270347)
    out={}
    out['grid']=[integer_grid(n,d) for n,d in ((2,9),(3,4),(4,2))]
    print(out['grid'],flush=True)
    for k,f,t in [('random',rational,120),('hull',hull,320),('local',local,90)]:
        out[k]=f(rng,t)
        print(k,out[k],flush=True)
    out['tradeoff_cases']=tradeoff(rng)
    print(out['tradeoff_cases'],flush=True)
    Path('review_dh_tests.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
