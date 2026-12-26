"""Small exhaustive and randomized checks, independent of neural-network code."""
from itertools import product
from random import Random
import math


def sequential(x):
    return sum(a*b for a,b in zip(x,x[1:]))


def ascending(x,mod=None):
    n=len(x)
    rows=[(v,v,0) for v in x]
    for layer in range((n-1).bit_length()-1):
        gap=1<<layer
        out=[]
        for j,(a,b,u) in enumerate(rows):
            c,d,v=rows[(j-gap)%n]
            y=u+v+b*c
            out.append((a,d,y if mod is None else y%mod))
        rows=out
    return [total for a,d,total in rows]


def descending(x,mod=None):
    n=len(x)
    m=(n-1)//2
    rows=[[v]+[0]*(m-1) for v in x]
    for layer in reversed(range(1,(n-1).bit_length()-1)):
        gap=1<<layer
        rows=[[v for pair in zip(row[:m//2],rows[(j-gap)%n][:m//2]) for v in pair] for j,row in enumerate(rows)]
    ix=range(m)
    out=[]
    for j,left in enumerate(rows):
        right=rows[(j-1)%n]
        u=[left[k] for k in ix]+[0]
        v=[right[k] for k in ix]
        y=sum((u[i]+u[i+1])*z for i,z in enumerate(v))
        out.append(y if mod is None else y%mod)
    return out


def reversibility():
    # A query in the odd stream must recover one independent symbol of y.
    checks=0
    for K,M in [(2,8),(3,5),(4,6),(8,4)]:
        outputs=set()
        for u in product(range(K),repeat=M):
            pairs=tuple((a+b)%K for a,b in zip(u,u[1:]+(0,)))
            reconstructed=tuple(sum((-1)**(j-i)*pairs[j] for j in range(i,M))%K for i in range(M))
            assert reconstructed==u
            outputs.add(pairs);checks+=1
        assert len(outputs)==K**M
    return checks


def three_coords():
    count=0
    for K in (2,3,4,5,8,16):
        signatures=set()
        for a,b,E in product(range(K),repeat=3):
            c=(1-b)%K;d=(E+a*b-a)%K
            z=(a,c,d,b)
            scores=tuple(sequential((l,)+z+(r,))%K for l,r in [(0,0),(1,0),(0,1)])
            assert scores==(E,(E+a)%K,(E+b)%K)
            signatures.add(scores);count+=1
        assert len(signatures)==K**3
    return count


def cube():
    count=0
    for a,b,u in product(range(-6,7),repeat=3):
        if max(map(abs,(a,b,u)))!=6:continue
        one=(a,6,u,b)
        two=(-a,6,-u,-b)
        gap=max(abs(sequential((l,)+one+(r,))-sequential((l,)+two+(r,))) for l,r in product((-6,6),repeat=2))
        assert gap==12*(abs(a+u)+abs(a)+abs(b)) and gap>=72
        count+=1
    return count


def test():
    rng=Random(16319)
    tested=0
    for L in range(4,10):
        n=(1<<L)+1
        for mod in (None,2,7,256):
            x=[rng.uniform(-1,1) if mod is None else rng.randrange(mod) for j in range(n)]
            one=ascending(x,mod);two=descending(x,mod)
            for i,(a,b) in enumerate(zip(one,two)):
                z=[x[i-r] for r in range(n-1)]
                target=sequential(z)
                if mod is not None:target%=mod
                assert math.isclose(a,target,abs_tol=1e-10)
                assert math.isclose(b,target,abs_tol=1e-10)
                tested+=1
    print('depth 4..9 output comparisons',tested,'reverse input codes',reversibility(),
          'endpoint triples',three_coords(),'cube points',cube())


if __name__=='__main__':test()
