"""One fixed Gumbel target, two proposal positions. Python standard library."""
from fractions import Fraction as F
import math
I=5/math.e-10/math.exp(2)
CHI=.5*math.exp(-4)*I

def lower(v,d):
    """Finite exact lower bound from two disjoint sets, clipped at zero."""
    d=F(d)
    m=min(v//2,1//d)
    if m<2:raise ValueError("Require V>=4 and 0<delta<=1/2")
    a=m*d
    lost=a*(1-a)**2/((1-d)*(1-d+a*(1-a)))
    # E B'<=3a. Exceptional probability P(B>=m-1) by independent exponential arrivals.
    exception=math.prod(t*d/(1+t*d) for t in range(2,m+1))
    first=(a/(1+d)-lost)/m
    return dict(m=m,a=a,retained=first,exception=exception,total=max(F(0),first-3*a/m**2-exception))

def limits(c):
    if c<0:raise ValueError("Scale must be non-negative")
    x=min(1,c/2)
    return 1-(1-x)**2/(1+x*(1-x)),1-CHI*(2-2*x)**2/72

def upper(v,d,g):
    if not (0<g<1/6 and 0<d<=1/6 and v*d<=2-12*g+1e-14):raise ValueError("Outside certificate range")
    return d*(1-2*CHI*g*g+(10+3/g)*d)

def proposal(q,e,d,g,extra):
    """Return original pair, possible swap and its probability.

    The caller supplies one fresh independent unit-rate exponential extra.
    """
    v=len(q)
    if v<3 or len(e)!=v or not(0<g<1/6 and 0<d and v*d<=2-12*g+1e-14):
        raise ValueError("Require V>=3, 0<g<1/6, 0<V*delta<=2-12g")
    j=min((i for i in range(v) if q[i]),key=lambda i:e[i]/q[i])
    l=min((i for i in range(v) if i!=j and q[i]),key=lambda i:e[i]/q[i],default=None)
    other=l if l is not None else (j+1)%v
    pair=(j,other)
    t=e[j]/q[j]
    fake=t+extra/q[j]
    if l is None or fake<e[l]/q[l]:l=j;u=fake
    else:u=e[l]/q[l]
    if not 1<=u<=2:return pair,None,0
    y=1-t/u
    low=[i for i in range(v) if q[i]<=g*d]
    m=len(low)
    if m*d<=1-4*g:
        if not g<y<1-g:return pair,None,0
        w=g/(1-y)
    else:
        if not d/q[j]+g<y<1-g:return pair,None,0
        w=1
    bad=[i for i in low if i not in (j,l) and e[i]<q[i]*u+d*t]
    if len(bad)!=1:return pair,None,0
    i=bad[0]
    if e[i]>=(q[i]+d)*t:return pair,None,0
    return pair,i,.5*w*math.exp(m*d*t-4)

def choose(q,e,d,g,rng):
    pair,i,prob=proposal(q,e,d,g,rng.expovariate(1))
    if i is not None and rng.random()<prob:return pair[0],i
    return pair

def table():
    for c in (F(1,2),F(1),F(3,2),F(19,10),F(2),F(5),F(100)):
        x=float(c)
        a,b=limits(x)
        row=dict(c=x,liminf_at_least=a,limsup_at_most=b)
        if c<2:
            g=(2-x)/12
            row["V_for_positive_finite_gap_over_delta"]=math.ceil(x*(10+3/g)/(2*CHI*g*g))+1
        yield row

if __name__=="__main__":
    from pathlib import Path
    import json
    Path('phase_exp_table.json').write_text(json.dumps(list(table()),indent=2))
