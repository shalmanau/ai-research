"""Exhaustive check of the untouched-prefix theorem. Pure Python, no downloads.
Toy recurrence has a shared update per step, an autonomous causal prefix cache and
a separate output head. The tied and budget-change counterexamples are intentional.
"""
from itertools import product
from math import tanh,exp,log,fsum
from functools import lru_cache

N=4
TOK=tuple(range(N))
B=2
PROMPT=(1,3)
T=5
IN=((.25,-.35),(-.2,.9),(.6,.11),(-.62,.45))
OUT=((-1.,1.),(.9,1.1),(1.2,-.4),(-.1,-.8))
EDIT=tuple((-.75,r[1]) if i==B else r for i,r in enumerate(IN))
assert sum(x!=y for a,b in zip(IN,EDIT) for x,y in zip(a,b))==1


@lru_cache(maxsize=None)
def model(ids,edit=False,budget=2,tied=False,ban=False):
    inp=EDIT if edit else IN
    rows=[inp[t] for t in ids]
    for _ in range(budget):
        s,t=0.,0.;tmp=[]
        for i,(a,b) in enumerate(rows):
            s+=a;t+=b
            x=tanh(.56*a-.33*b+.85*s/(i+1))
            y=tanh(.75*b+.21*a+.49*t/(i+1))
            tmp.append((x,y))
        rows=tmp
    a,b=rows[-1];out=inp if tied else OUT
    weights=[exp(a*x+b*y) if not ban or j!=B else 0. for j,(x,y) in enumerate(out)]
    return tuple(w/fsum(weights) for w in weights)


def kl(p,q):
    return fsum(x*log(x/y) for x,y in zip(p,q) if x)


def full(edit,ban=False):
    p={():1.}
    for _ in range(T):
        target={}
        for prefix,mass in p.items():
            prob=model(PROMPT+prefix,edit,ban=ban)
            for x in TOK:
                target[prefix+(x,)]=mass*prob[x]
        p=target
    return p


def check():
    n=0
    for m in range(T):
        for h in product(TOK,repeat=m):
            if B not in h:
                assert model(PROMPT+h)==model(PROMPT+h,True)
                n+=1
    assert model(PROMPT,False,tied=True)!=model(PROMPT,True,tied=True)
    assert model(PROMPT,False,2)!=model(PROMPT,True,1)
    assert model((B,)+PROMPT,False)!=model((B,)+PROMPT,True)
    p,q=full(False),full(True)
    assert list(p)==list(q)
    assert abs(fsum(p.values())-1.)<1.e-12 and abs(fsum(q.values())-1.)<1.e-12
    hit=lambda h: h[:h.index(B)+1] if B in h else ()
    first={hit(h) for h in p}
    bound=tv=entropy=0.
    for prefix in first:
        a=[p[h] for h in p if hit(h)==prefix]
        b=[q[h] for h in q if hit(h)==prefix]
        mass=fsum(a)
        assert abs(mass-fsum(b))<1.e-15
        if not prefix or len(prefix)==T:
            assert a==b
        else:
            bound+=mass
            ap,bp=[x/mass for x in a],[x/mass for x in b]
            tv+=mass*.5*fsum(abs(x-y) for x,y in zip(ap,bp))
            entropy+=mass*kl(ap,bp)
    assert 0<tv<bound and abs(tv-.5*fsum(abs(p[z]-q[z]) for z in p))<1.e-12
    assert abs(entropy-kl(p.values(),q.values()))<1.e-12
    assert full(False,True)==full(True,True)
    print('untouched conditional distributions',n,'matched exactly')
    print('matched first-hit prefix masses',len(first),'complete continuations',len(p))
    print('TV',tv,'bound P(first hit before T)',bound,'KL',entropy)
    print('all blocked-B probabilities match exactly')
    print('counterexamples passed: tied head, history starts with B, changed budget')


if __name__=='__main__':check()
