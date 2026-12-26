"""How far a 2x2 array is from one with additive states and arbitrary scales.

For each query give a primal and dual objective. No labels or tuning needed
once the desired norm has been specified. All linear algebra in FP64.
"""
from itertools import combinations
import numpy as np
from pathlib import Path
import csv


HERE=Path(__file__).resolve().parent
SIGN=np.array([1.,-1.,-1.,1.])


def gram(x):
    assert x.ndim==3 and x.shape[1]==4
    x=np.asarray(x,dtype="d")*SIGN[None,:,None]
    return x@x.transpose(0,2,1)


def solve(G):
    """Minimum squared norm over the convex hull of four rows.

    Enumerate every affine face. In case a rank-deficient face has several
    minimizers, a proper subface also contains one, so it suffices to retain
    one arbitrary affine minimizer per face.
    """
    assert G.ndim==3 and G.shape[1:]==(4,4) and G.dtype==np.dtype("d")
    n=len(G)
    assert np.isfinite(G).all() and np.allclose(G,G.transpose(0,2,1),rtol=1.e-12,atol=1.e-14)
    val=np.full(n,np.inf)
    best=np.zeros((n,4))
    eye=np.eye(4)
    for count in range(1,5):
        for support in combinations(range(4),count):
            e=eye[support[0]]
            if count==1:
                raw=np.broadcast_to(e,(n,4))
            else:
                M=eye[list(support[1:])]-e
                L=M@G@M.T
                b=M@G@e
                c=(np.linalg.pinv(L,hermitian=True,rcond=2.e-13)@b[...,None])[...,0]
                raw=e-c@M
            ok=raw.min(1)>-1.e-9
            a=np.maximum(0.,raw)
            a=a/a.sum(1,keepdims=True)
            objective=np.einsum("ni,nij,nj->n",a,G,a)
            take=ok&(objective<val)
            val[take]=objective[take]
            best[take]=a[take]
    assert np.isfinite(val).all() and np.min(val)>-1.e-7
    upper=np.sqrt(np.maximum(val,0))
    dots=(G@best[...,None])[...,0]
    lower=np.maximum(0.,dots.min(1)/np.maximum(upper,1.e-12))
    lower=np.minimum(lower,upper)
    A=np.sqrt(np.maximum(G.sum((1,2)),0.))/4
    assert np.all(A+1.e-5>=upper)
    return A,lower,upper,best


def centered_teacher(logits,target,teacher):
    """Unnormalized student logits [n,4,v], raw teacher logits [n,v]."""
    n,_,v=logits.shape
    assert teacher.shape==(n,v) and target.shape==(n,)
    rows=np.arange(n)
    theta=teacher.astype("d")
    theta[rows,target]=-np.inf
    weights=np.exp(theta-theta.max(1,keepdims=True))
    weights=np.sqrt(weights/weights.sum(1,keepdims=True))
    tmp=logits.astype("d")
    return (tmp[rows,:,target][...,None]-tmp)*weights[:,None,:]


def synthetic():
    r=np.random.default_rng(863014)
    testcount=0;worst=0.;worstadd=0.
    for d in (1,2,3,7,128):
        n=200
        z=r.normal(size=(n,4,d))
        # Affine additive states with arbitrary per-corner gain.
        z[:,3]=z[:,1]+z[:,2]-z[:,0]
        u=z*np.exp(r.normal(size=(n,4,1))*.8)
        A,lo,hi,p=solve(gram(u))
        assert np.median(A)>.1
        check=np.linalg.norm(np.sum(u*(p*SIGN)[...,None],1),axis=1)
        worstadd=max(worstadd,check.max())
        assert np.max(check)<1.e-8 and np.max(lo)<1.e-5
        # Random arbitrary arrays, compared with explicit primal/dual vectors.
        z=r.normal(size=(n,4,d))
        A,lo,hi,p=solve(gram(z))
        e=np.sum(z*(p*SIGN)[...,None],1)
        check=np.linalg.norm(e,axis=1)
        dot=np.sum(z*e[:,None,:],axis=-1)*SIGN[None,:]
        dual=np.maximum(0.,dot.min(1)/np.maximum(check,1.e-12))
        gap=np.maximum(hi-lo,check-dual)
        worst=max(worst,np.max(gap))
        assert np.max(gap)<1.e-5
        assert np.max(abs(check-hi))<1.e-5
        fitted=z-SIGN[None,:,None]*e[:,None,:]
        assert np.max(abs(np.sum(fitted*(p*SIGN)[...,None],1)))<1.e-10
        # Every signed row has an interaction at least c along a fixed coordinate.
        x=r.normal(size=(n,1,d))
        extra=r.uniform(.15,1,size=(n,4,1))
        v=np.concatenate([np.repeat(x,4,axis=1)*0.,extra*SIGN[None,:,None]],axis=-1)
        A,lo,hi,p=solve(gram(v))
        np.testing.assert_allclose(lo,extra.min(1).ravel(),atol=1.e-10)
        np.testing.assert_allclose(hi,extra.min(1).ravel(),atol=1.e-10)
        testcount+=3*n
    # Compare weighted log odds before and after softmax.
    for v in (2,7,1025):
        n=50
        teacher=r.normal(size=(n,v))
        target=r.integers(v,size=n)
        z=r.normal(size=(n,4,v))
        z0=centered_teacher(z,target,teacher)
        lp=lambda q:q-np.logaddexp.reduce(q,axis=-1,keepdims=True)
        z1=centered_teacher(lp(z),target,lp(teacher))
        np.testing.assert_allclose(z0,z1,atol=1.e-12)
    print("synthetic 2x2 arrays",testcount,"max primal-dual",worst,"max scaled-additive",worstadd)
    print("logit normalization checks",150)


if __name__=="__main__":synthetic()
