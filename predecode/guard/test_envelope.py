"""Independent finite games and stream checks for multi-drafter and node-dependent tariffs."""
import math,random,sys
from itertools import product,chain
from functools import lru_cache
from guard.certificate import size,spine,paths,build,verify,needed,covers,unspine
from guard.tariff import affine,compile_tree,TariffGuard,chain_quote
from guard.portfolio import Portfolio,InsufficientWidth
def binary(n):
    if n==0:
        yield {};return
    for i in range(-1,n):
        j=n-2-i
        for a,b in product([None] if i<0 else binary(i),[None] if j<0 else binary(j)):
            yield {k:v for k,v in enumerate([a,b]) if v is not None}
def all_binary(n):return list(chain(*(binary(i) for i in range(n+1))))
def subsets(t):
    # All rooted prefix subtrees, without using the threshold algorithm.
    if not t:yield {};return
    for pick in product(*[[None]+list(subsets(u)) for u in t.values()]):
        yield {w:v for w,v in zip(t,pick) if v is not None}
def worst(t,p,calc):
    # Enumerate maximal paths to the bonus token, including an out-of-alphabet token.
    # An unguessed reference token leaves that child's subtree unpaid.
    out=[0]
    for w in set(t)|{100}:
        if w in t:
            out.append(worst(t[w],p[w],calc) if w in p else calc(t[w]))
    return max(out)
def exact(t,f):
    return min(f[size(p)]+worst(t,p,lambda node:exact(node,f)) for p in subsets(t))
def tariff_small():
    count=pairs=0
    rng=random.Random(74125)
    for n in range(7):
        tariffs=[affine(n,*v) for v in [(1,0),(0,1),(1,1),(6,2),(11,1)]]
        for j in range(3):tariffs.append(tuple(sorted(rng.randint(1,32) for i in range(n+1))))
        for t in binary(n):
            for f in tariffs:
                q=compile_tree(t,f);count+=1
                assert q.cost==exact(t,f)
                assert covers(t,q.first)
                assert f[size(q.first)]+worst(t,q.first,lambda x:exact(x,f))==q.cost
                if n<=4:
                    for alt in all_binary(n):
                        assert q.unpaid(alt)==worst(t,alt,lambda x:exact(x,f));pairs+=1
                if f==affine(n,1,0):assert q.first==t and q.cost==1
    print('small_games',count,'quotes',pairs)
    cases=0
    for n in range(8):
        for a,b in [(1,0),(0,1),(1,1),(37,2)]:
            f=affine(8,a,b)
            r=tuple(i%2 for i in range(n));t=spine(r);opt=compile_tree(t,f)
            assert opt.cost==f[n]
            for j in range(9):
                for p in product(range(2),repeat=j):
                    due=chain_quote(r,p,f);cases+=1
                    assert due==f[j]+opt.unpaid(spine(p))
                    if a>0 and b>0:assert (due<=f[n])==(r==p)
    print('chain_decisions',cases)
def independent(y,callback,eos,bill):
    # Only starts the reference decoder on its own boundaries.
    u=0;total=0;out=[];ends=[]
    while u<len(y):
        t=callback(tuple(y[:u]));total+=bill(t);halt=False
        while u<len(y):
            w=y[u];u+=1;out.append(total)
            if w in eos:halt=True;break
            if w not in t:break
            t=t[w]
        ends.append(u)
        if halt:break
    return out,ends
def streams(n=3200):
    rng=random.Random(6153);complete=refs=0
    library=all_binary(5);small=all_binary(2);alld=all_binary(6)
    for i in range(n):
        tables=[[rng.choice(small) for j in range(11)] for k in range(3)]
        bases=[lambda x,table=tab:table[(len(x)*2+sum(x))%11] for tab in tables]
        alt=[rng.choice(alld) for j in range(11)]
        candidate=lambda x:alt[(len(x)+sum(x))%11]
        L=rng.randint(3,110)
        y=[rng.randrange(2) for _ in range(rng.randint(1,L))]
        eos=set()
        if i%3==0:
            at=rng.randrange(len(y));y[at]=2;eos={2}
        if i%5==1:eos={1}
        k=[0,0,0] if i%2 else [rng.randrange(4) for j in bases]
        cap=[z+rng.randrange(3) if rng.random()<.54 else None for z in k]
        v=Portfolio(bases,6,L,allowances=k,caps=cap,eos=eos).run(y,candidate)
        timeline=[j for j,s in enumerate(v.refs[0].steps,1) for i in range(s.start,s.end)]
        for idx,(r,b) in enumerate(zip(v.refs,bases)):
            costs,ends=independent(y,b,eos,lambda t:1)
            assert r.ref_ends==ends and r.y==y[:len(costs)]
            assert len(costs)==len(timeline)
            assert max(a-c for a,c in zip(timeline,costs))<=k[idx]
            refs+=len(costs)
        base=[rng.choice(library) for j in range(7)];cb=lambda x:base[(len(x)+sum(x))%7]
        spec=tuple(sorted(rng.randint(1,41) for j in range(7)))
        extra=0 if i%2 else rng.randrange(61)
        a=TariffGuard(cb,spec,L,extra,eos).run(y,candidate if i%7 else None)
        truth,ends=independent(y,cb,eos,lambda t:spec[size(t)])
        assert a.ref_at==truth and a.ref_rounds==len(ends) and a.tokens==y[:len(truth)] and a.peak<=extra
        assert max(x-y for x,y in zip(a.our_at,truth))<=extra
        complete+=len(truth)
    print('portfolios',n,'individual_prefixes',refs,'tariff_prefixes',complete)
def sharp():
    bases=[lambda y,i=i:spine([i,i,i]) for i in range(2)]
    try:Portfolio(bases,5,11).plan({})
    except InsufficientWidth as e:assert e.width==5 and e.minimum==6
    else:raise AssertionError()
    v=Portfolio(bases,6,11).plan({});assert size(v)==6
    # Every feasible individual tree smaller than the full union has a defeating extension.
    defeats=0
    for cand in subsets(v):
        if cand==v:continue
        witness=min(set(paths(v))-set(paths(cand)),key=len)
        y=witness+(3,)
        assert len(verify(cand,y))<len(verify(bases[y[0]](()),y));defeats+=1
    print('sharp_union',defeats)
def illustration():
    t={}
    for i in range(6):
        t={0:t,1:t};n=size(t)
        if i<2:continue
        for a,b in [(0,1),(4,1),(16,1),(48,1),(1,0)]:
            f=affine(n,a,b);p=compile_tree(t,f)
            print('binary',i+1,'nodes',n,'units',a,b,'full',f[n],'minimax',p.cost,'begin',size(p.first))
if __name__=='__main__':tariff_small();sharp();streams();illustration()
