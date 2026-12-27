"""Finite witness inequalities, slot count, and direct Gaussian quadrature."""
from pathlib import Path
import math
import json
import platform
import numpy as np

HERE=Path(__file__).parent


def loss(v,reverse):
    r=v-1
    return (r-math.log1p(r) if reverse else v*math.log1p(r)-r) if abs(r)<.5 else (
        v-1-math.log(v) if reverse else v*math.log(v)-v+1)


def slope(v,reverse):return 1-1/v if reverse else math.log(v)


def check_one(z,v,reverse,a=None):
    if z<1:
        if reverse:
            alpha=0.
            m=1-z+z*math.log(z)
            gamma=z*math.exp(1/z-1)-1
            delta=1-z
        else:
            alpha=math.log(.5/z)
            m=min(z*loss(1/z,reverse)-alpha,z-.25)
            gamma=alpha-math.log(.25/z)
            delta=math.log(1/z)-alpha
    else:
        if a is None:
            k=math.floor(z)
            alpha=z*(loss((k+1)/z,reverse)-loss(k/z,reverse))
        else:
            alpha=(a-.5)/z
            k=math.floor(z/(1-alpha) if reverse else z*math.exp(alpha))
        assert k>=1
        gamma=alpha-slope(k/z,reverse)
        delta=slope((k+1)/z,reverse)-alpha
        m=min(z*loss(k/z,reverse)-alpha*k,z*loss((k+1)/z,reverse)-alpha*(k+1))
    assert min(gamma,delta)>=-1e-12
    x=v.sum()
    frac=v%1
    penalty=np.minimum(gamma*frac,delta*(1-frac)).sum()
    ref=z*loss(x/z,reverse)
    rhs=m+alpha*x-penalty
    norm=max(1.,abs(ref),abs(m),abs(alpha*x),abs(penalty))
    return float((rhs-ref)/norm)


def certificates(g):
    allchecks={}
    for i in range(10000):
        z=math.exp(g.uniform(math.log(.1),math.log(500)))
        n=int(g.integers(1,41))
        mode=i%3
        if mode==0:v=g.integers(1,20,size=n)+g.standard_normal(n)*1e-6
        elif mode==1:v=np.exp(g.uniform(-15,8,size=n))
        else:
            v=g.exponential(size=n)
            v*=z/v.sum()*math.exp(g.uniform(-.5,.5))
        a=g.random()
        for reverse in (False,True):
            typ="reverse" if reverse else "forward"
            allchecks.setdefault(typ,[]).append(check_one(z,v,reverse))
            if z>=4:
                allchecks.setdefault(typ+"_tilted",[]).append(check_one(z,v,reverse,a))
    for z in (.1,.25,.5,.75,.99,1.,1.001,1.5,2.,5.,8.9,100.,500.):
        for v in (np.ones(1),np.ones(5),np.array([3.,1.,7.]),np.ones(max(1,math.floor(z)))):
            for reverse in (False,True):
                typ="reverse" if reverse else "forward"
                allchecks.setdefault(typ+"_integer",[]).append(check_one(z,v,reverse))
    return {k:dict(n=len(v),max_excess=max(v),violations=sum(x>1e-9 for x in v)) for k,v in allchecks.items()}


def support(g):
    count=0
    for b in (2,3,7,16,31,64):
        for rho in g.uniform(.125,5,size=100):
            t=g.random(100)
            images=t[:,None,None]+np.arange(-1,7)[None,None,:]-np.arange(b)[None,:,None]/b
            multiplicity=((images>=0)&(images<rho)).sum(axis=(1,2))
            exact=np.ceil(b*(rho-t))-np.ceil(-b*t)
            np.testing.assert_array_equal(multiplicity,exact)
            assert np.all((multiplicity==math.floor(b*rho))|(multiplicity==math.ceil(b*rho)))
            count+=len(t)
    upper=lambda t:np.array([[1.,t],[0.,1.]])
    lower=lambda t:np.array([[1.,0.],[t,1.]])
    err=0.
    for t in g.uniform(.1,10,10000)*np.tile([1,-1],5000):
        matrix=upper(t-1)@lower(1.)@upper(1/t-1)@lower(-t)
        err=max(err,float(np.max(abs(matrix-np.diag([t,1/t])))))
    return dict(slot_counts=count,shear_products=10000,shear_error=err)


def integrated(b):
    roots,w=np.polynomial.legendre.leggauss(8)
    y=(np.arange(-8*b,8*b)[:,None]+(roots[None,:]+1)/2)/b
    u0=y%1
    phase=np.minimum(u0,1-u0)
    u=1+phase
    intphase=phase+.5*phase**2
    inverse=1.25*np.floor(y)+np.where(u0<.5,intphase,1.25-intphase)
    g=np.exp(-.5*inverse**2)/np.sqrt(2*np.pi)
    dy=w[None,:]/(2*b)
    q=g*u
    c2=np.sum(g/u*dy)
    z=b*u
    k=np.floor(z)
    rho=z-k
    def cost(offset,rev):
        t=(k+offset-z)/z
        return t-np.log1p(t) if rev else (1+t)*np.log1p(t)-t
    values=[]
    for rev in (False,True):
        contribution=(1-rho)*cost(0,rev)+rho*cost(1,rev)
        values.append(float(np.sum(contribution*q*dy)*b*b/c2))
    return dict(B=b,C2=float(c2),forward=values[0],reverse=values[1],max_error=max(abs(v-1/12) for v in values))


def main():
    g=np.random.default_rng(91531)
    out=dict(python=platform.python_version(),numpy=np.__version__,checks=certificates(g),support=support(g),
             integration=[integrated(b) for b in (8,16,32,64,128,256,512,1024)])
    out["ok"]=(not any(r["violations"] for r in out["checks"].values()) and out["support"]["shear_error"]<1e-10
               and max(r["max_error"] for r in out["integration"][-2:])<1e-4)
    (HERE/"convex_results.json").write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print(out)
    assert out["ok"]


if __name__=="__main__":main()
