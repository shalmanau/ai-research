"""Check the repeated-block constructions and the analytic probes of attention.md."""
from math import sqrt,sinh,cosh,tanh,exp,isclose
from random import Random
from itertools import chain


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def sigma(z):
    return 1/(1+exp(-z))


def direct(q,k,s):
    # Evaluate by softmax on the two original logits rather than the logistic identity.
    def pair(j):
        a,b=exp(s*dot(q[j],k[j])),exp(s*dot(q[j],k[j+1]))
        return b/(a+b)
    return sum(pair(j) for j in range(len(q)-1))


def ascending(q,k,s,L):
    h=[(v,u,s*dot(u,v),0.) for u,v in zip(q,k)]
    def combine(a,b):
        first,u,bias,E=a
        other,v,base,F=b
        return first,v,base,E+F+sigma(s*dot(u,other)-bias)
    for t in range(L):
        h=[combine(cell,h[(i-(1<<t))%len(q)]) for i,cell in enumerate(h)]
    return [cell[-1] for cell in h]


def descending(q,k,s,L):
    m=1<<(L-1)
    d=len(q[0])
    empty=(0.,)*d
    def initial(u,v,kind):
        return [u]+[empty]*(m-1-kind), [v]+[empty]*(m-2+kind), s*dot(u,v) if not kind else 0.
    h=[(initial(u,v,0),initial(u,v,1)) for u,v in zip(q,k)]
    def weave(a,b):
        return list(chain.from_iterable(zip(a[:m//2],b[:m//2])))
    def merge(a,b):
        asks=weave(a[0],b[0])
        revkeys=weave(b[1],a[1])
        return (asks,revkeys[:-1],a[2]),(asks[:-1],revkeys,0.)
    for t in range(L-1,0,-1):
        h=[merge(a,h[(i-(1<<t))%len(q)][1]) for i,(a,_) in enumerate(h)]
    result=[]
    for i,(even,_) in enumerate(h):
        odd=h[(i-1)%len(q)][1]
        assert all((len(msg[0])+len(msg[1]))*d+1==(2*m-1)*d+1 for msg in (even,odd))
        u,rev_even,base=even
        v,rev_odd,_=odd
        evenkeys=list(reversed(rev_even))
        oddkeys=list(reversed(rev_odd))
        # evenkeys starts at token 2. Token 0 contributes only its scalar own logit.
        E=sigma(s*dot(u[0],oddkeys[0])-base)
        for j in range(m-1):
            E+=sigma(s*(dot(v[j],evenkeys[j])-dot(v[j],oddkeys[j])))
            E+=sigma(s*(dot(u[j+1],oddkeys[j+1])-dot(u[j+1],evenkeys[j])))
        result.append(E)
    return result


def test_circuits():
    rng=Random(47752)
    compared=0
    worst=0.
    for L in range(4,8):
        n=(1<<L)+1
        for d in [1,2,5,16,64]:
            scale=1/sqrt(d)
            for binary in (False,True):
                draw=lambda:rng.choice([-1.,1.]) if binary else rng.uniform(-1,1)
                q,k=[[tuple(draw() for _ in range(d)) for _ in range(n)] for _ in range(2)]
                one=ascending(q,k,scale,L)
                two=descending(q,k,scale,L)
                for i,(a,b) in enumerate(zip(one,two)):
                    x=[q[i-j] for j in range(n-1)];y=[k[i-j] for j in range(n-1)]
                    target=direct(x,y,scale)
                    worst=max(worst,abs(a-target),abs(b-target))
                    assert isclose(a,target,abs_tol=1e-10) and isclose(b,target,abs_tol=1e-10)
                    compared+=1
    print('depth 4..7, dimensions 1,2,5,16,64, all paired outputs',compared,'max_abs_error',worst)


def test_probes():
    tests=0
    def D(a,b):return sigma(a-b)-sigma(-a-b)
    def C(a,b):return (sigma(a-b)+sigma(-a-b))/2-sigma(-b)
    for d in (1,2,3,7,16,32,64,128,256,1024,4096):
        s=1/sqrt(d)
        eps=s**3/1024
        for r in range(-100,101):
            x=r/100
            a=(.75+.25*x)*s
            b=x*s
            assert abs(D(a,b)-sinh(a)/(cosh(a)+cosh(b)))<1e-12
            assert abs(C(a,b)-sinh(b)*(cosh(a)-1)/(2*(cosh(a)+cosh(b))*(1+cosh(b))))<1e-12
            assert abs(sigma(s/d)-sigma(-s/d))>=s**3/4>4*eps
            assert D(s,b)-D(-s,-b)>=s/2>4*eps
            assert D(s,b/2)-D(s/2,-b/2)>=s/16>4*eps
            assert C(a,s/2)>=s**3/384>2*eps
            assert C(a,-s/2)<=-s**3/384
            assert tanh(s/2)-tanh(s/4)>=s/16>2*eps
            tests+=1
    print('identity and separation test groups',tests)


if __name__=='__main__':
    test_probes()
    test_circuits()
