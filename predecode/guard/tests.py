"""Independent checks for the exact call guarantee, including adversarial shifts of alignment."""
from guard.certificate import *
from random import Random
from itertools import product
from bisect import bisect_left
import sys
def calls(ends,i):return 0 if i<=0 else bisect_left(ends,i)+1
def independent2(y,base,eos=()):
    # Flatten complete proposal paths to an unordered set, test membership from scratch.
    t=0;ends=[]
    while t<len(y):
        nodes=list(paths(base(y[:t])))
        k=0
        while t+k<len(y) and y[t+k] not in eos and y[t:t+k+1] in nodes:k+=1
        t=min(t+k+1,len(y))
        ends.append(t)
        if y[t-1] in eos:break
    return ends
def check(y,b,x,w,k=1,cap=1,eos=(),maxlen=512):
    g=Guard(b,w,maxlen,initial=k,cap=cap,eos=eos)
    steps=g.run(y,x)
    e=independent2(y,b,eos)
    assert e==independent(y,b,eos)==g.ref_ends
    z=[s.end for s in steps]
    assert tuple(g.y)==y[:e[-1]] and len(z)<=len(e)+k
    assert all(0<=s.mandatory<=s.nodes<=w and s.after>=0 for s in steps)
    minimum=0
    for i in range(1,len(g.y)+1):
        gap=calls(z,i)-calls(e,i)
        assert gap<=k
        if cap is not None:assert gap-minimum<=cap+1
        minimum=min(minimum,gap)
    if cap is not None:
        for i,s in enumerate(steps):
            assert all((j+1-i)<=len([p for p in e if s.start<p<=steps[j].end])+cap for j in range(i,len(z)))
    return g
def witness():
    b=lambda y:spine([1]*(3 if len(y)%2==0 else 1))
    alt=lambda y:spine([0,0,0])
    naive=lambda y:alt(y) if not y else b(y)
    for n in (16,32,128,512):
        y=(1,)*n
        ref=independent(y,b)
        switch=independent(y,naive)
        protected=check(y,b,alt,3,1,1,maxlen=n)
        print(n,len(ref),len(switch),len(protected.steps),[s.end for s in protected.steps[:5]])
        assert (len(ref),len(switch),len(protected.steps))==(n//4,n//2+1,n//4+1)
def trees(w):
    yield {}
    if w<1:return
    for c in (0,1):
        for t in trees(w-1):yield {c:t}
    if w<2:return
    for n in range(w-1):
        for a in trees(n):
            if size(a)!=n:continue
            for b in trees(w-2-n):yield {0:a,1:b}
def exhaustive(n=6,w=2):
    bank=list(trees(w))
    assert len({tuple(paths(q)) for q in bank})==len(bank)
    cnt=0
    for m in range(1,n+1):
        for t in product((0,1),repeat=m):
            for i,b in enumerate(bank):
                for j,x in enumerate(bank):
                    for k in (0,1):
                        z=check(t,lambda h:b,lambda h:x,w,k,k,maxlen=m)
                        cnt+=1
    print('exhaustive fixed trees',cnt,'cases')
def necessity(w=4):
    bank=list(trees(w));cnt=bad=0
    for b in bank:
        for p in bank:
            for horizon in range(1,w+3):
                # If proposal misses a needed descendant the shortest witness extends by one bonus word.
                required=needed(b,horizon)
                ok=covers(p,required);cnt+=1
                gap=set(paths(required))-set(paths(p))
                assert ok==(not gap)
                if gap:
                    s=min(gap,key=len)+(2,)
                    assert len(s)<=horizon
                    assert len(verify(p,s))<len(s)==len(verify(b,s))
                    bad+=1
                else:
                    for s in product((0,1,2),repeat=min(horizon,3)):
                        assert len(verify(p,s))>=len(verify(b,s))
    print('necessary coverage',cnt,'cases;',bad,'explicit adverse continuations')
def randtree(r,w):
    nodes=[()];out={}
    for _ in range(r.randint(0,w)):
        p=r.choice(nodes)+(r.randrange(3),)
        if p not in nodes:nodes.append(p)
    return build(nodes[1:])
def random_checks(n=1500):
    r=Random(311210)
    num=0
    for i in range(n):
        m=r.randint(1,70);w=r.randint(0,12);k=r.randint(0,4)
        cap=r.choice((k,None,k+1,k+3));t=tuple(r.choices([0,1,2],weights=[5,3,1],k=m))
        b=[randtree(r,w) for _ in range(10)];x=[randtree(r,w) for _ in range(10)]
        f=lambda y:b[(len(y)+sum(y))%10];h=lambda y:x[(len(y)*3+sum(y))%10]
        g=check(t,f,h,w,k,cap,(2,) if i%7==0 else (),r.choice((m,m+1,512)))
        num+=len(g.steps)
    print('causal changing trees, length limits, EOS, early stop',n,'streams',num,'calls')
def invalid():
    g=Guard(lambda _:spine([0]),2,5,initial=0,cap=0)
    for f in (lambda:g.commit([0]),lambda:g.plan(spine([0]*3))):
        try:f()
        except (ValueError,RuntimeError):continue
        raise AssertionError('missing failure')
    p=g.plan(spine([1]))
    assert covers(p,spine([0]))
    for seq in ([0],[2,1],[],[0]*9):
        try:g.commit(seq)
        except (ValueError,RuntimeError):continue
        raise AssertionError('invalid transcript was admitted')
    g.commit((0,1))
    print('invalid proposal, ordering and non-maximal accepted prefix rejected')
if __name__=='__main__':
    witness();invalid();exhaustive();necessity();random_checks()
