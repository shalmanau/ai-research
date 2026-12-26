"""Independent exact graph checks for phase-based heterogeneous recurrent retrieval.

Use Python standard library only. Each attention/update layer is one unit of depth.
"""
from fractions import Fraction
from itertools import product
from math import ceil, floor

def matches(j,K,R,linear):
    if not j:
        return (0,)
    p,r=divmod((j-1)*(R-1),K-1)
    assert 0<=p<R-1
    return (p+1,p+2) if linear and r>0 and p+2<R else (p+1,)

def graph(schedule,D,interpolate,brute=False):
    # h[j][d] stores input to layer d in iteration j. Each node depends on chosen KV inputs.
    table=[]
    grouped={}
    peak=0
    for K in schedule:
        h=[[0]*D for _ in range(K)]
        cur=0
        for j in range(K):
            for d in range(D):
                h[j][d]=cur
                v=cur
                linear=d in interpolate
                if brute:
                    for R,history in table:
                        a=Fraction((j-1)*(R-1),K-1)+1 if j else Fraction(0)
                        pick={floor(a)}
                        if linear:
                            pick.add(min(ceil(a),R-1))
                        v=max(v,*(history[s][d] for s in pick))
                else:
                    for R,g in grouped.items():
                        for s in matches(j,K,R,linear):
                            v=max(v,g[s][d])
                cur=v+1
        peak=max(peak,cur)
        if brute:
            table.append((K,h))
        elif K in grouped:
            g=grouped[K]
            for j in range(K):
                for d in range(D):
                    g[j][d]=max(g[j][d],h[j][d])
        else:
            grouped[K]=h
    return peak

def grid(seq):
    return sorted({Fraction(j,K-1) for K in seq for j in range(K-1)})

def small():
    n=0
    for K,R in product(range(2,34),repeat=2):
        for j in range(1,K):
            t=Fraction(j-1,K-1)
            for s in matches(j,K,R,True):
                assert Fraction(s-2,R-1)<t
            s,=matches(j,K,R,False)
            assert Fraction(s-1,R-1)<=t
            n+=1
    print("rational phase tests",n)
    cases=0
    for length in range(1,5):
        for seq in product((2,3,4,5),repeat=length):
            count=1+len(grid(seq))
            for D in (1,2,3):
                for m in range(1<<D):
                    use={d for d in range(D) if m&(1<<d)}
                    value=graph(seq,D,use)
                    assert value==graph(seq,D,use,brute=True)
                    assert value>=max(seq)*D
                    if use.issubset({0}) or len(set(seq)-{2})<2:
                        assert value<=count*D
                    cases+=1
    print("all schedules through length 4, every interpolation subset, two evaluators",cases)

def long():
    count=0
    for smallK in range(3,10):
        for largeK in range(smallK+1,12):
            S=smallK-1;L=largeK-1
            v=ceil(Fraction(L,S))
            assert 1<v<L
            assert v+1 in matches(2,smallK,largeK,True)
            assert 2 in matches(v,largeK,smallK,True)
            seq=[largeK,smallK]*12+[largeK]
            for D in (2,3,5):
                assert graph(seq,D,set(range(D)))>=D*(largeK+12)
                if L%S==0:
                    for d in range(1,D):
                        assert graph(seq,D,{d})>=D*(largeK+12)
                count+=1
    print("alternating heterogeneous budgets with nonzero late-layer weights",count)
    for K,R in [(3,4),(3,9),(4,6),(5,9)]:
        for D in (1,2,4):
            seq=[R,K]*64+[R]
            labels=[set(),{0},{D-1},set(range(D))]
            print("budgets",R,K,"layers",D,"n",len(seq),"phase cap",D*(len(grid(seq))+1),
                "floor/first/last/all",*[graph(seq,D,z) for z in labels])

if __name__=="__main__":
    small();long()
