"""Exact ranks independently recomputed from actual descendants, not from interval union."""
from quadratic import *
import itertools,sys,random,json,time
from fractions import Fraction
def ratrank(a,n):
    m=[[Fraction(int(v)) for v in row] for row in a]
    k=0
    for j in range(n):
        r=next((i for i in range(k,len(m)) if m[i][j]),None)
        if r is None:continue
        m[k],m[r]=m[r],m[k]
        lead=m[k][j]
        m[k]=[v/lead for v in m[k]]
        for i in range(k+1,len(m)):
            a=m[i][j]
            if a:m[i]=[x-a*y for x,y in zip(m[i],m[k])]
        k+=1
    return k
def independent(w,p,a,b):
    # Derive leaves and reachable final outputs from the explicit DAG.
    M=len(w);N=M+1;P=[i for i in steps(M) if p&i]
    F=[i for i in steps(M) if not(p&i) and i!=a]
    S={0}
    for v in P:S|={k-v for k in S}
    S=sorted(S)
    reach={a*b}
    for v in F:reach|={k+v for k in reach}
    rows=set()
    for c in reach:
        full={c-r for r in range(M)}
        assert set(S)<=full
        other=full.difference(S)
        assert not {j%N for j in other}.intersection({j%N for j in S})
        for j in other:rows.add(tuple(w[abs(i-j)] for i in S))
    A={tuple(w[abs(i-j)] for i in S) for j in S}
    r=ratrank(rows,len(S))
    return r,int(ratrank(rows|A,len(S))>r)
def suite():
    start=time.monotonic();rng=np.random.default_rng(433)
    ranks=cc=orders=schedules=blind=entries=0;worst=0.
    for M in (2,4,8,16,32,64):
        s=steps(M)
        # Trivial, rank-one, sign-alternating and sparse kernels and generic random ones.
        tests=[(0,)*M,(1,)*M,tuple((-1)**i for i in range(M))]
        tests+=[lag(M,i) for i in (range(M) if M<=16 else [0,1,2,3,7,M//2,M-1])]
        tests+=[tuple(map(int,rng.integers(-2,3,M))) for _ in range(8)]
        if M<=8:tests+=list(itertools.product([0,1],repeat=M))
        for w in dict.fromkeys(tests):
            dp=optimum(w);cc+=1
            if M<=16:
                for p in range(M):
                    for a in s:
                        if p&a:continue
                        for b in (0,1):
                            v=cost_parts(w,p,a,b)
                            assert v==independent(w,p,a,b),(w,p,a,b,v)
                            assert v==cost_parts(w,p,a,1-b)
                            ranks+=1
            sample=list(itertools.permutations(s))
            if M<=32:
                widths=[max(profile(w,q)) for q in sample]
                assert dp['width']==min(widths)
                assert dp['ties']==widths.count(min(widths));orders+=len(widths)
            if M>16:sample=[s,s[::-1],dp['plan'],tuple(map(int,rng.permutation(s)))]
            for q in sample:
                net=Compile(w,q)
                x=rng.uniform(-1,1,(4,M+1))
                y=net(x);ref=direct(x,w)
                d=np.max(abs(y-ref))
                assert np.allclose(y,ref,rtol=0,atol=2.e-10),(w,q,d)
                worst=max(d,worst)
                entries+=x.size;schedules+=1
                j=int(rng.integers(M+1));x[:,j]*=-1
                assert np.array_equal(net(x)[:,j-1],y[:,j-1]);blind+=len(y)
        print(M,cc,ranks,orders,schedules,entries,blind,worst,round(time.monotonic()-start,2),flush=True)
    for L in range(4,11):
        M=1<<L;w=lag(M,1);s=steps(M)
        assert max(profile(w,s))==3 and max(profile(w,s[::-1]))==M//2
    # One descendant alone understates shared width in this example.
    w=lag(64,1)
    assert cost_parts(w,7,8)==(2,1)
    print(json.dumps(dict(kernels=cc,independent_cuts=ranks,exhaustive_orders=orders,
      runs=schedules,positions=entries,blind=blind,max_abs_error=worst,
      seconds=time.monotonic()-start)))
if __name__=='__main__':suite()
