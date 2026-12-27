"""Sharp bounds for a verifier that cannot output its rejected proposal.

All inputs may be fractions, including a partial list of proposed IDs, where
the unseen branches are free. Also checks the rows archived by protocol DI.
"""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from random import Random
from collections import Counter
import json,gzip,sys


def no_return(p,q,m):
    assert len(p)==len(q)==len(m)
    assert sum(q)<=1 and sum(p)<=1 and min(p)>=0 and min(q)>=0
    assert all(0<=a<=b for a,b in zip(m,q))
    rejected=1-sum(m)
    excess=sum(max(0,a-b) for a,b in zip(m,p))
    unreachable=max(x+y-2*a-rejected for x,y,a in zip(p,q,m))
    return excess,max(excess,unreachable)


def exact_grid():
    # Exhaustively assign individual units of rejected mass. An arbitrary
    # completion of the partial proposals can choose any output symbol.
    rng=Random(271214)
    trials=0;gaps=0
    for _ in range(160):
        n=rng.randrange(2,5)
        letters=tuple(range(n))
        mass=rng.randrange(1,7)
        p0=Counter(rng.choices(letters,k=mass));q0=Counter(rng.choices(letters,k=mass))
        p=[p0[j] for j in letters];q=[q0[j] for j in letters]
        k=rng.randrange(1,n+1)
        m=[rng.randrange(1+v) if j<k else 0 for j,v in enumerate(q)]
        scale=lambda x:[Q(z,mass) for z in x[:k]]
        L,J=no_return(scale(p),scale(q),scale(m))
        choices=[]
        for j in range(n):
            options=[z for z in letters if z!=j or j>=k]
            choices += [options]*(q[j]-m[j])
        best=Q(1)
        for assignments in product(*choices):
            b=Counter(assignments)
            dist=Q(sum(max(0,m[j]+b[j]-p[j]) for j in letters),mass)
            best=min(best,dist)
        assert best==J and L<=J
        trials+=1;gaps+=int(L<J)
    return dict(trials=trials,gaps=gaps)


def summarize(rows):
    a=1e-10
    return dict(n=len(rows),unrestricted_above=sum(L>.01+a for L,J in rows),
                restricted_above=sum(J>.01+a for L,J in rows),
                restricted_strict=sum(J>L+a for L,J in rows),
                gap_above=sum(J>L+.01+a for L,J in rows),
                gap_max=float(max(J-L for L,J in rows)),unrestricted_max=float(max(L for L,J in rows)),
                restricted_max=float(max(J for L,J in rows)))


def audit(partial):
    data=json.loads(gzip.decompress(Path('../data/dilocal/di-medium.json.gz').read_bytes()))
    assert data['start']==448 and data['count']==192
    if not partial:assert data['complete'] and len(data['runs'])==192
    out={'grid':exact_grid()}
    for t,T in enumerate((1.,.8,.5)):
        rows=[]
        for item in data['runs']:
            s=item['stats'][t];assert s['T']==T
            p,q,m,h=[list(map(Q,s[key])) for key in ('p','q','accepted','diagonal')]
            assert len(p)==8 and m==list(map(min,q,h))
            L,J=no_return(p,q,m)
            assert abs(float(L)-s['lower'])<1e-11 and J<=s['upper']+1e-10
            # The output contributed by all other branches for a token j
            # where its own draft would be rejected cannot exceed the sum
            # of other known rejection masses. Verify on the stored top 8.
            D=sum(b-a for b,a in zip(q,m))
            for z,b,a in zip(s['partial_raw'],q,m):
                assert a-1e-10<=z<=a+D-(b-a)+1e-10
            rows.append((L,J))
        out[str(T)]=summarize(rows)
    return out


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    partial='--partial' in sys.argv
    out=audit(partial)
    s=json.dumps(out,indent=2,sort_keys=True,allow_nan=False)
    print(s)
    if not partial:Path('review_forced.json').write_text(s+'\n')
