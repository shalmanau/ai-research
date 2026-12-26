"""Outward-rounded verification of the one-entry SwiGLU bound.

Assume standard IEEE binary64 operations on finite numbers and round-to-nearest for
+,-,*,/,sqrt. Independent attention heads range over all causal probability vectors.
The claim is about real arithmetic on the given FP32 input states and BF16 weights.
This file never estimates quality on language, later states, or signed logits.
"""
from fractions import Fraction
from pathlib import Path
import math
import csv
import hashlib
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from check_ba_box import weights,CACHE,FILES,HERE,write

WIDTH=20
BASE=2**WIDTH
EPS=(9.999e-6,1.0001e-5)
TARGET=1000


def dn(x):
    return np.nextafter(x,-np.inf)


def up(x):
    return np.nextafter(x,np.inf)


def point(x):
    a=np.asarray(x,dtype="d")
    return a,a


def add(x,y):
    return dn(x[0]+y[0]),up(x[1]+y[1])


def mul(x,y):
    prod=[i*j for i in x for j in y]
    return dn(np.minimum.reduce(prod)),up(np.maximum.reduce(prod))


def inv(x):
    assert (x[0]>0).all()
    return dn(1./x[1]),up(1./x[0])


def total(x):
    """Fixed tree, one nextafter outward per addition, last dimension."""
    a,b=x
    while a.shape[-1]>1:
        if a.shape[-1]%2:
            z=np.zeros_like(a[...,:1])
            a=np.concatenate((a,z),-1)
            b=np.concatenate((b,z),-1)
        a=dn(a[...,::2]+a[...,1::2])
        b=up(b[...,::2]+b[...,1::2])
    return a[...,0],b[...,0]


def rms_sq(x):
    return add(mul(total(mul(x,x)),inv(point(x[0].shape[-1]))),EPS)


def root(x):
    assert (x[0]>0).all()
    return dn(np.sqrt(x[0])),up(np.sqrt(x[1]))


def normalized(x):
    return mul(x,tuple(u[...,None] for u in inv(root(rms_sq(x)))))


def split_matrix(x,axis):
    """Each stored approximation is two signed 20-bit digits times 2**scale."""
    lo,hi=x
    assert lo.ndim==2 and lo.shape==hi.shape and (lo<=hi).all()
    if lo is hi:
        mid=lo
    else:
        mid=(lo+hi)*.5
    scale=math.frexp(float(np.max(abs(mid))))[1]-2*WIDTH
    assert -130<scale<60
    raw=np.trunc(np.ldexp(mid,-scale))
    assert np.max(abs(raw))<BASE**2
    high=np.trunc(raw/BASE)
    low=raw-high*BASE
    assert np.max(abs(low))<BASE and np.max(abs(high))<BASE
    rounded=np.ldexp(raw,scale)
    rad=up(np.maximum(abs(lo-rounded),abs(hi-rounded)).max(axis=axis))
    # Integer sum of <=1536 terms of <=40 bits is exact in binary64.
    mag=np.ldexp(np.sum(abs(raw),axis=axis),scale)
    return high,low,scale,rad,mag


def dot(x,y):
    """Rigorous matrix interval without a BLAS relative-error estimate."""
    n=x[0].shape[1]
    assert n==y[0].shape[0] and 0<n<=1536
    ha,la,sa,ra,ma=split_matrix(x,1)
    hb,lb,sb,rb,mb=split_matrix(y,0)
    # The sum of absolute products for every dot is < 1536 * (2**20)**2 < 2**51.
    # np.einsum with optimization disabled performs plain sums of products.
    def term(a,b,shift):
        v=np.einsum("ik,kj->ij",a,b,optimize=False)
        return point(np.ldexp(v,sa+sb+shift))
    center=add(add(term(ha,hb,2*WIDTH),term(la,lb,0)),
               add(term(ha,lb,WIDTH),term(la,hb,WIDTH)))
    t=up(ra[:,None]*mb[None,:])
    s=up(ma[:,None]*rb[None,:])
    c=up(up(n*ra[:,None])*rb[None,:])
    err=up(up(t+s)+c)
    return dn(center[0]-err),up(center[1]+err)


def constants():
    # Rational proof of kappa < 0.483, no exp or root solver in the verifier.
    p=Fraction(221775,100000)
    assert (p-2)*sum(p**m/math.factorial(m) for m in range(13))>2
    assert p*(p-2)<Fraction(483,1000)
    # sigma(g)>=1-exp(-g)>=1-2^-40 for g>=40.
    return up(483./1000),1.-2.**-40


def test():
    bound,small=constants()
    assert Fraction.from_float(float(bound))>=Fraction(483,1000)
    assert Fraction.from_float(float(small))==1-Fraction(1,2**40)
    rng=np.random.default_rng(140951)
    f=Fraction.from_float
    tested=0
    for n in (1,7,128,1536):
        x=rng.normal(size=(3,n))*rng.choice([1.,1.e-6,1.e6],size=(3,n))
        y=rng.normal(size=(n,4))*rng.choice([1.,1.e-6,1.e6],size=(n,4))
        lower,upper=dot(point(x),point(y))
        for i in range(len(x)):
            for j in range(y.shape[1]):
                ref=sum(f(a)*f(b) for a,b in zip(x[i],y[:,j]))
                assert f(lower[i,j])<=ref<=f(upper[i,j])
                tested+=1
    print("rational reference dot products",tested)


def pulls(w,c,inp,V,O):
    """Output projection then grouped values. Both readout directions at once."""
    W=point(np.stack((w,c)))
    blocks=[]
    for head in range(12):
        projected=dot(W,point(O[:,head]))
        block=dot(projected,point(V[head//4]))
        blocks.append(mul(block,point(inp)))
    return tuple(np.stack([u[i] for u in blocks]).transpose(2,1,0).reshape(1536,24) for i in range(2))


def first(h,w,inp,V,O,c):
    """Independent lower bound on |SiLU(g)*x| on the first token of each row."""
    y=mul(normalized(point(h)),point(inp))
    values=dot(y,point(V.reshape(384,1536).T))
    heads=tuple(np.repeat(x.reshape(len(h),3,128),4,axis=1).reshape(len(h),1536) for x in values)
    projected=dot(heads,point(O.reshape(1536,1536).T))
    z=add(point(h),projected)
    r2=rms_sq(z)
    gate_and_channel=dot(z,point(np.stack((w,c),axis=1)))
    gl=gate_and_channel[0][:,0]
    bl=np.maximum(gate_and_channel[0][:,1],-gate_and_channel[1][:,1])
    assert (bl>0).all() and (dn(gl/root(r2)[1])>40).all()
    upper_kappa,lower_sigmoid=constants()
    flo=dn(dn(dn(gl*bl)/r2[1])*lower_sigmoid)
    price=dn(flo/up(TARGET*upper_kappa))
    assert np.isfinite(price).all() and (price>0).all()
    return price,flo


def verdict(h,proj,w,c,price):
    scores=dot(normalized(point(h)),proj)
    fixed=dot(point(h),point(np.stack((w,c),axis=1)))
    peak=[]
    for sign in (-1,1):
        # upper bound on sign*b + price*a, with price a fixed, positive lower coefficient
        index=0 if sign<0 else 1
        additive=up(up(price*fixed[1][:,0])+sign*fixed[index][:,1])
        writes=up(up(price*scores[1][:,:12])+sign*scores[index][:,12:])
        ceiling=np.maximum.accumulate(writes,axis=0)
        joint=total(point(ceiling))[1]
        peak.append(up(additive+joint))
    result=np.maximum(peak[0],peak[1])
    assert np.isfinite(result).all() and result[0]>0
    return result[1:]


def verify(data,proj):
    w,inp,V,O,c=data
    rows=[]
    for key in FILES:
        file=CACHE/("path-llama-"+key+"-2-128-10-0.npy")
        digest=hashlib.sha256(file.read_bytes()).hexdigest()
        a=np.load(file,mmap_mode="r")
        assert a.shape==(12,2,128,1536) and a.dtype==np.float32
        prices,flo=first(a[2:8,:,0].reshape(-1,1536).astype("d"),*data)
        for k,price in enumerate(prices):
            step,row=divmod(k,2)
            result=verdict(a[step+2,row].astype("d"),proj,w,c,price)
            ok=(result<0)
            rows.append(dict(data=key,step=step+3,row=row,total=len(ok),passed=int(ok.sum()),
                             f0_lower=flo[k],price=price,worst_pass=result[ok].max() if ok.any() else "",
                             flags="".join(map(str,ok.astype(int))),state_sha=digest))
        passes=sum(r["passed"] for r in rows if r["data"]==key)
        print(key,"guaranteed",passes,"of",12*127)
    write("ba-product-verified",rows)


if __name__=="__main__":
    test()
    data=weights(extra=True)
    w,inp,V,O,c=data
    projections=pulls(w,c,inp,V,O)
    print("largest interval width on linear forms",float(np.max(projections[1]-projections[0])))
    verify(data,projections)
