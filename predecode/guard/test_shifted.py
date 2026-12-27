"""Independent small-game enumeration, including wrong updates, censoring and repeated edits."""
from itertools import product
from math import log,ceil
from random import Random
from guard.shifted import Shifted,Identity,Dictionary,Threshold,EMPTY,prefix_costs,BASE,RHO_NUM,RHO_DEN

def words(abc,k):
    for n in range(k+1):yield from product(abc,repeat=n)
def brute(x,y):
    # All mappings on a binary alphabet. Subsequence mistake bound = changed types.
    best=len(y)
    for f in product(range(2),repeat=2):
        z=[f[t] for t in x];charge=sum(a!=b for a,b in enumerate(f) if a in x)
        best=min(best,charge+prefix_costs(z,y)[-1])
    return best
def mistakes(maxcost):
    return int(log(BASE)/log(RHO_DEN/RHO_NUM)*maxcost+1.e-10)
def walk(x,limit,learner,maxb):
    full=Shifted(x,learner);other=Shifted(x,learner,maxb)
    tested=count=leaves=sums=largest=0
    def visit(a,b,h):
        nonlocal tested,count,leaves,sums,largest
        q=brute(x,h) if isinstance(learner,Dictionary) else prefix_costs(x,h)[-1]
        assert a.states and min(a.states.values())<=q
        assert a.mistakes<=mistakes(q) and a.check_mass()
        assert {k:v for k,v in a.states.items() if v<=maxb}==b.states
        assert b.check_mass()
        if q<=maxb:
            assert b.states and b.mistakes<=mistakes(q)
            count+=1
        if not b.states:leaves+=1
        tested+=1
        largest=max(largest,len(a.states))
        if len(h)==limit:return
        for v in (0,1):
            c=a.clone();d=b.clone()
            c.feed(v);d.feed(v)
            visit(c,d,h+(v,))
    visit(full,other,())
    return tested,count,leaves,largest
def random_check():
    r=Random(353234);checks=0;ok=0;wmax=0
    for _ in range(250):
        m=r.randint(2,31)
        src=[r.randrange(m) for i in range(r.randint(5,55))]
        k=r.randint(0,m)
        truth=[int(a>=k) for a in src]
        clean=truth[:r.randint(3,len(src))]
        y=clean[:]
        for j in range(r.randrange(4)):
            i=r.randrange(len(y)+1)
            y[i:i+r.randrange(2)]=[r.randrange(2)]*r.randrange(2)
        d=prefix_costs(truth,y)
        th=Threshold(m)
        bound=(m+1).bit_length()-1
        cap=bound+d[-1]
        t=Shifted(src,th,cap)
        for i,v in enumerate(y):
            t.feed(v,True)
            assert t.states and min(t.states.values())<=d[i+1]+bound
            assert t.mistakes<=mistakes(d[i+1]+bound)
            checks+=1
        wmax=max(wmax,t.peak)
        for w in (1,4,8):
            test=Shifted(src,th,cap);calls=i=0
            while i<len(y):
                future=test.draft(w)
                calls+=1
                for j in range(len(future)+1):
                    a=y[i];test.feed(a);i+=1
                    assert calls<=ceil((i+w*mistakes(d[i]+bound))/(w+1))
                    ok+=1
                    if i==len(y) or j==len(future) or a!=future[j]:break
            assert test.mistakes==t.mistakes
    print('threshold prefixes',checks,'speculative prefixes',ok,'peak states',wmax)
def main():
    assert 20**100*RHO_NUM**589<RHO_DEN**589
    assert (13**100)*(6154**529)<10000**529
    assert RHO_NUM*380==RHO_DEN*457//2
    for l in (Identity(),Dictionary()):
        a=[walk(x,6,l,2) for x in words(range(2),5)]
        print(type(l).__name__,'prefixes',sum(u[0] for u in a),'within cap',sum(u[1] for u in a),
              'exhausted',sum(u[2] for u in a),'peak',max(u[3] for u in a),flush=True)
    random_check()
if __name__=='__main__':main()
