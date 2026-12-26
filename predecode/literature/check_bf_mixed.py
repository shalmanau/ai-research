"""Independent finite-difference and source-weight checks for bf-mixed.md."""
from fractions import Fraction as F
import itertools,math
from pathlib import Path
import numpy as np
import csv


def T(x):
    out=[]
    s=F(0)
    for i,a in enumerate(x,1):
        s+=a
        out.append(a+s/i)
    return out


def layers(x,l):
    for _ in range(l):x=T(x)
    return x


def examples(q,n,sources,l):
    zero=[F(0)]*n
    matrix=[]
    for p in sources:
        x=zero.copy();x[p-1]=F(1)
        matrix.append(x)
    first=F(0);last=F(0)
    for bits in itertools.product((0,1),repeat=q):
        x=[sum((m[i]*v for v,m in zip(bits,matrix)),start=F(0)) for i in range(n)]
        sign=(-1)**(q-sum(bits))
        last+=sign*layers(x,l)[-1]**q
        first+=sign*layers([t**q for t in T(x)],l-1)[-1]
    direct=math.factorial(q)*math.prod(layers(row,l)[-1] for row in matrix)
    assert direct==last
    mixed=math.factorial(q)*(1+F(1,sources[-1]))/sources[-1]**(q-1)
    c=zero.copy();c[sources[-1]-1]=mixed
    assert first>=layers(c,l-1)[-1]
    for j in range(sources[-1],n):c[j]=F(math.factorial(q),(j+1)**q)
    assert first==layers(c,l-1)[-1]
    return first,last


def arithmetic():
    count=0
    for q in (2,3,4):
        for n in (6,9,13):
            for l in (1,2,4):
                first,last=examples(q,n,tuple(range(1,q+1)),l)
                a,b=examples(q,n,tuple(range(n-q,n)),l)
                count+=4
    print("rational finite-difference identities",count)


def factors():
    def W(T,i):return math.prod(0 if s>i else 1 if s==i else F(1,s) for s in T)
    def V(p,l,i):
        if p>i:return 0.
        if p==i:return 1.
        return (1.+math.log(i/p))**(l-1)/i if l else 0.
    count=0;worst=0.
    for i in range(1,13):
        for q in range(4):
            for T in itertools.combinations(range(1,i+1),q):
                ws=[W(T,j) for j in range(1,i+1)]
                right=W(T,i)
                assert sum(ws,start=F())<=i*right
                for p in range(1,i+1):
                    if p in T:continue
                    for l in range(5):
                        a=sum(V(p,l,j)*float(w) for j,w in enumerate(ws,1))/i
                        b=V(p,l+1,i)*float(right)
                        assert a<=2*b+1.e-14
                        count+=1;worst=max(worst,a/b)
    print("weighted harmonic inequalities",count,"largest ratio",worst)


def asymptotic():
    rows=[]
    for n in (64,256,1024,4096,16384,65536):
        idx=np.arange(1,n+1,dtype="d")
        def step(X):return X+np.cumsum(X,axis=1)/idx
        for q in (2,3,4):
            for l in (2,3,5):
                for name,ids in (("early",range(q)),("late",range(n-q-1,n-1)),("separated",[0]+list(range(n-q,n-1)))):
                    f=np.zeros((q,n))
                    f[np.arange(q),ids]=1
                    Z=step(f)
                    if name=="early":
                        y=(math.factorial(q)*Z.prod(0))[None,:]
                        for _ in range(l-1):y=step(y)
                        value=y[0,-1]
                        scale=(1+np.log(n))**(l-2)/n
                    else:
                        for _ in range(l-1):Z=step(Z)
                        value=math.factorial(q)*Z[:,-1].prod()
                        scale=((1+np.log(n))**(l-1) if name=="separated" else 1.)/n**q
                    ratio=value/scale
                    assert np.isfinite(ratio) and ratio>0
                    rows.append(dict(length=n,order=q,depth=l,setting=name,value=value,scale=scale,ratio=ratio))
                    if q==2 and l==3:
                        print("q2 L3",n,name,"value/scale",round(ratio,8))
    with Path(__file__).with_name("bf-mixed.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__=="__main__":
    arithmetic();factors();asymptotic()
