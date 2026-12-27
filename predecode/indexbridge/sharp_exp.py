"""Sharp small-TV list with a fixed shared exponential target. Python standard library."""
from fractions import Fraction as F
import math

def lower(v,k,d,a):
    """Finite worst-pair lower bound. Exact for rational d and a."""
    if not (1<=k<=v-2 and 1<=a and 0<d and (v-1)*a*d<1):
        raise ValueError("Require 1<=K<=V-2, a>=1, 0<(V-1)*a*delta<1")
    m=v-1
    h=1-m*a*d
    def p(r,b):
        return math.prod((r-j)*d/(1+(r-j)*d) for j in range(b))/(1+(r-b)*d)
    A=h*p(m,k)+m*a*d*p(m-1,k)
    D=m*a*d*h*p(m-1,k-1)/(a+1-a*d+d*(m-k)*(a+1))
    first=(m-2)*A/(m*(m-1))
    second=min(m-2,m-k)*D/(m*(m-1))
    return dict(first_probability=A,second_probability=D,first=first,second=second,total=first+second)

def upper(v,k,d,eta=None):
    """Finite upper certificate. Does not switch to a different proposal when loose."""
    if not (1<=k<v and 0<d<1):raise ValueError("Require 1<=K<V and 0<delta<1")
    if k==1:return dict(total=2*d)
    if eta is None:eta=d*math.sqrt(v)
    if eta<=0 or eta+d>=1:raise ValueError("Require eta>0 and delta+eta<1")
    b=k-1
    c=v*d
    cp=(v+1)*d
    rho=eta/((v-1)*d)
    chi=(1-eta-d)**(-b-2)
    first=d*c**b*chi*(2+(b+1)*rho)
    second=d*c**(b+1)*(b+2)*(1+chi*(1+(b+1)*rho)/(1-eta-d))
    third=(2*b+3*b*(b+1))*d*d*cp**(b-1)
    fourth=(b+1)*d*d*cp**b/eta
    return dict(main=first,overflow=second,reserved=third,no_reserve=fourth,total=first+second+third+fourth)

def choose(q,clocks,k,delta,rng,eta=None):
    """O(V) plus top-K/ordering. Draws extra uniforms only for randomized omissions.

    Input q is a probability vector, clocks are shared Exp(1) realizations.
    The target uses argmin_i clocks[i]/p[i] with the same clocks.
    """
    v=len(q)
    if not 1<=k<v:raise ValueError("Require 1<=K<V")
    if len(clocks)!=v:raise ValueError("Mismatched clock count")
    if eta is None:eta=delta*math.sqrt(v)
    if not 0<delta<1 or (k>1 and not 0<eta<1-delta):raise ValueError("Outside certificate range")
    j=min((i for i in range(v) if q[i]),key=lambda i:clocks[i]/q[i])
    if k==1:return [j]
    l=min((i for i in range(v) if i!=j and q[i]),key=lambda i:clocks[i]/q[i],default=None)
    t=clocks[j]/q[j]
    protect=False
    if l is not None:
        second=clocks[l]/q[l]
        protect=(q[j]*(second-t)<=(delta+eta*q[j])*second)
    active=[i for i in range(v) if i!=j and clocks[i]<(q[i]+delta)*t]
    b=k-1
    if len(active)<=b:
        out=[j]+active
        if protect and l not in active:
            if len(active)==b:out.remove(rng.choice(active))
            out.append(l)
        if len(out)==k:return out
        used=set(out)
        tail=sorted((i for i in range(v) if i not in used),key=lambda i:clocks[i]/(q[i]+delta))
        return out+tail[:k-len(out)]
    if len(active)==k and (not protect or l in active):
        if rng.random()<1/b and any(q[i] for i in active):
            omit=min((i for i in active if q[i]),key=lambda i:rng.random()/q[i])
        else:omit=rng.choice(active)
        if protect and omit==l:omit=rng.choice([i for i in active if i!=l])
        return [j]+[i for i in active if i!=omit]
    if protect:return [j,l]+[i for i in active if i!=l][:b-1]
    return [j]+active[:b]

def table():
    for k in (1,2,3,4,8):
        for root in (10,100,1000,100000):
            v=root**2
            d=F(1,v**2)
            norm=d*(v*d)**(k-1)
            lower_parts=lower(v,k,d,F(root))
            upper_parts=upper(v,k,d,d*root)
            assert lower_parts["total"]<=upper_parts["total"]
            yield {"K":k,"V":v,"delta":str(d),"scale":str(norm),
                   **{"lower_"+key:float(x/norm) for key,x in lower_parts.items() if not key.endswith("probability")},
                   **{"upper_"+key:float(x/norm) for key,x in upper_parts.items()}}

if __name__=="__main__":
    import json
    from pathlib import Path
    Path("sharp_exp_table.json").write_text(json.dumps(list(table()),indent=2))
