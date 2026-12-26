"""Numerical checks of the repeated-block constructions and witness environments for q=k."""
from math import sqrt,sinh,cosh,tanh,exp
from random import Random
from itertools import chain
rng=Random(4649)

def dot(x,y):return sum(u*v for u,v in zip(x,y))
def scaled(x,t):return [t*z for z in x]
def norm(x):return sqrt(dot(x,x))
def unit(d):
    x=[rng.gauss(0,1) for _ in range(d)]
    return scaled(x,1/norm(x))
def sample(d):return scaled(unit(d),rng.random())
def D(a,b):return sinh(a)/(cosh(a)+cosh(b))
def sign(y):return 1 if y>=0 else -1
def direct(xs,s):
    def pair(x,y):
        a,b=exp(s*dot(x,x)),exp(s*dot(x,y))
        return b/(a+b)
    return sum(pair(x,y) for x,y in zip(xs,xs[1:]))
def asc(xs,s):
    messages=[(x,x,0.) for x in xs]
    while len(messages)>1:
        messages=[(a,e,E+F+1/(1+exp(s*(dot(b,b)-dot(b,c)))))
                  for (a,b,E),(c,e,F) in zip(messages[::2],messages[1::2])]
    return messages[0][2]
def desc(xs,s):
    m=len(xs)//2
    messages=[[x]+[None]*(m-1) for x in xs]
    while len(messages)>2:
        n=len(messages)//2
        messages=[list(chain.from_iterable(zip(a[:m//2],b[:m//2]))) for a,b in zip(messages[:n],messages[n:])]
    ordered=list(chain.from_iterable(zip(*messages)))
    assert ordered==xs
    return direct(ordered,s)
def desc_env(m,d,s,kind):
    v=unit(d)
    if kind==0:
        u=[sample(d) for _ in range(m)]
        u[rng.randrange(m)]=v
    elif kind==1:
        u=[scaled(v,(-1)**j) for j in range(m)]
    elif kind==2:
        u=[scaled(v,0.) for j in range(m)]
        u[0]=v
    else:
        u=[scaled(v,rng.uniform(-1,1)) for j in range(m)]
        u[rng.randrange(m)]=v
    a=[D(s*dot(x,v),s*dot(x,x)) for x in u]
    b=[D(s*dot(x,v),s) for x in u]+[0]
    odd=[scaled(v,sign(a[j]+b[j+1])) for j in range(m)]
    def test(t):
        return direct(list(chain.from_iterable(zip([scaled(x,t) for x in u],odd))),s)
    gap=abs(test(1)-test(-1))
    assert abs(gap-sum(abs(a[j]+b[j+1]) for j in range(m)))<1e-10
    return gap
def asc_env(d,s,kind):
    u=unit(d) if kind==0 else sample(d)
    w=unit(d) if kind==1 else sample(d)
    e=unit(d)
    a=1 if kind>=2 else rng.random()
    t=a*rng.choice([-1,1])
    if kind==3:
        w=scaled(e,-.9*sign(t))
        u=scaled(e,0.)
    I=D(s*t,s*t*t)+D(s*dot(e,w),s)
    def flank(x):return scaled(x,sign(I)/norm(x)) if norm(x)>0 else e
    left,right=flank(u),flank(w)
    def test(k):return direct([left,scaled(u,k),scaled(e,t*k),e,scaled(w,k),right],s)
    gap=abs(test(1)-test(-1))
    expected=abs(I)+D(s*norm(u),s)+D(s*norm(w),s*dot(w,w))
    assert abs(gap-expected)<1e-10
    return gap
def run():
    worst=0.;comparisons=tests=0;ratio=1e9
    for d in (1,2,4,8,16,64):
        s=1/sqrt(d)
        for L in range(4,9):
            n=(1<<L)+1
            q=[sample(d) for _ in range(n)]
            for j in range(7):
                x=[q[j-k] for k in range(n-1)]
                y=direct(x,s)
                worst=max(worst,abs(asc(x,s)-y),abs(desc(x,s)-y));comparisons+=1
            for _ in range(6):
                for kind in range(4):
                    ratio=min(ratio,min(asc_env(d,s,kind),desc_env(n//2,d,s,kind))/(.5*tanh(s)))
                    tests+=2
    assert worst<1e-10 and ratio>1-1e-10
    print('depth 4..8 dimensions 1,2,4,8,16,64 direct checks',comparisons,'max_abs_error',worst)
    print('witness environments',tests,'min_gap_over_lower_bound',ratio)
if __name__=='__main__':run()
