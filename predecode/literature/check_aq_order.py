"""Exact finite-difference and numerical checks for aq-order.md. CPU, pure Python."""
from math import comb,factorial,exp,sqrt,log,isclose,fsum
from fractions import Fraction

EPS=1/3

def first_examples():
    for q in range(1,13):
        for n in (q+1,q+17,10**3,10**9):
            diff=sum((-1)**(q-m)*comb(q,m)*Fraction(2*m,n+m) for m in range(q+1))
            rhs=Fraction((-1)**(q+1)*2*factorial(q))
            for j in range(1,q+1):rhs/=n+j
            assert diff==rhs
            v=lambda k,w:Fraction((1+k)*w,n+k)
            cross=v(1,1)-v(1,0)-v(0,1)+v(0,0)
            assert cross==Fraction(n-1,n*(n+1))
    print('48 rational checks for disjoint entries and 48 for shared K,V, q=1..12')

def radius(a,s=0):return sqrt(EPS+(1.+s+a*a)/3)
def g(a,s=0):return (s+a)/radius(a,s)

def explicit(L,i,k,r):
    # Literal layer-by-layer processing under one mixed K/R condition.
    # All pre-query rows are drawn from history r. Source for readout row i
    # uses K from k and V from B. Final block sees Q=X1/r, K=X2/r, V=X3/r.
    a=[0.]*(i+1)
    src=0.
    for _ in range(L-1):
        v=[g(x,r if j==0 else 0) for j,x in enumerate(a)]
        a=[x+fsum(v[:j+1])/(j+1) for j,x in enumerate(a)]
        a[-1]-=v[0]/(i+1)
        src+=g(src,k)
    mass=exp(k/(radius(a[i])*radius(src,k)))
    return a[i]+fsum(g(x) for x in a[1:])/(i+mass)

def cumulative(L,upto):
    # Streaming evaluation of all four corners, simplifying only the softmax
    # denominator difference to avoid subtracting close readouts for large i.
    src=0.;v0=[];hist=[0.]*L
    for _ in range(L-1):
        v0.append(g(src,1))
        src+=v0[-1]
    k0=1/radius(src,1)
    gamma=1/radius(0.)
    pref=(exp(gamma*k0)-1.)*v0[0]*gamma**(L-1)/factorial(L-1)
    for i in range(1,upto+1):
        f=m=0.
        for j in range(L-1):
            v=g(f)
            f+=(v0[j]+hist[j]+v)/(i+1)
            m+=(hist[j]+g(m))/(i+1)
            hist[j]+=v
        S=hist[-1]+g(m)
        hist[-1]+=g(f)
        mass=exp(k0/radius(m))
        diff=-S*(mass-1.)/((i+mass)*(i+1))
        if i in (1,2,7,32,63):
            scores=[[explicit(L,i,k,r) for r in range(2)] for k in range(2)]
            d0=scores[1][1]-scores[0][1]-scores[1][0]+scores[0][0]
            assert isclose(diff,d0,abs_tol=1e-13,rel_tol=1e-11),(scores,diff,d0)
        if i in (2**8,2**12,2**16,2**18):
            eq=-pref*log(i)**(L-1)/(i*i)
            yield (L,i,diff,eq,diff/eq)

if __name__=='__main__':
    first_examples()
    print('L i exact asymptotic ratio')
    for L in (2,3,4,6):
        result=list(cumulative(L,2**18))
        for row in result:print('%d %d %.9g %.9g %.9g'%row)
        assert all(z[2]<0 and z[4]>0 for z in result)
    print('20 comparisons with literal four-corner calculation passed')
