"""Two falsifications after the first BK results. No labels are provided to the readout.
Uses the original 24 x 4368 x 34 BE archive. Scipy HiGHS runs one thread via options.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
import warnings
import json,sys
from check_be import square,write,digest
warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)

S=np.array([1.,-1.,-1.,1.])
ROLES=12
EPS=.001


def lp(c,**kwargs):
    r=linprog(c,**kwargs,method="highs",options={"threads":1,"primal_feasibility_tolerance":1.e-9,
                "dual_feasibility_tolerance":1.e-9})
    if not r.success:
        raise RuntimeError(r.message)
    return r.x,r.fun


def gauge(z):
    norm=np.linalg.norm(z,axis=-1,keepdims=True)
    return z/np.where(norm==0.,1.,norm)


def signed(z):
    """Four row signs per edge. A null result must admit positive coefficients."""
    x=z-z.mean(-1,keepdims=True)
    norm=abs(x).sum(-1,keepdims=True)
    return (S[:,None]*x/np.where(norm==0.,1.,norm)).reshape(-1,z.shape[-1])


def dual(x):
    """Largest common signed margin for w in the unit infinity ball."""
    m,n=x.shape
    a=np.column_stack([-x,np.ones(m)])
    v,fun=lp(np.r_[np.zeros(n),-1.],A_ub=a,b_ub=np.zeros(m),bounds=[(-1.,1.)]*n+[(0.,None)])
    w=v[:-1]/max(1.,abs(v[:-1]).max())
    lower=max(0.,np.min(x@w))
    assert abs(lower+fun)<1.e-6
    return lower,w


def primal(x):
    """Shortest l1 distance to zero in the convex hull of all rows."""
    m,n=x.shape
    a=np.vstack([np.column_stack([x.T,-np.eye(n)]),np.column_stack([-x.T,-np.eye(n)])])
    v,fun=lp(np.r_[np.zeros(m),np.ones(n)],A_ub=a,b_ub=np.zeros(2*n),
                A_eq=np.r_[np.ones(m),np.zeros(n)][None],b_eq=np.ones(1))
    w=np.maximum(0.,v[:m])
    w=w/w.sum()
    upper=abs(w@x).sum()
    assert abs(upper-fun)<1.e-6
    return upper,w


def positive(x):
    """If the hull touches zero, maximize m times its smallest coefficient."""
    m,n=x.shape
    # Extra constraints may be linearly dependent; ask for an equality solution.
    eq=np.vstack([np.ones(m),x.T])
    b=np.r_[1.,np.zeros(n)]
    v,objective=lp(np.r_[np.zeros(m),-1.],A_eq=np.column_stack([eq,np.zeros(n+1)]),b_eq=b,
                    A_ub=np.column_stack([-np.eye(m),np.ones(m)]),b_ub=np.zeros(m))
    residual=abs(v[:-1]@x).sum()
    assert residual<1.e-6 and abs(v[:-1].sum()-1.)<1.e-7
    return v[:-1].min()*m,residual,v[:-1]


def recover(z,weights):
    """Explicit construction of a+b+d for all 48 rows under a feasible scaling.
    At edge e=(r,r+5) set potential g_r-g_s = U_e. b_{c,t}=2c*g_t.
    """
    centered=z-z.mean(-1,keepdims=True)
    norm=abs(centered).sum(-1,keepdims=True)
    scaled=centered/np.where(norm==0.,1.,norm)*weights.reshape(ROLES,4,1)*len(weights)
    u=(scaled*S[:,None]).mean(1)
    g=np.zeros_like(u)
    e=0
    visited=set()
    for _ in range(ROLES):
        f=(e+5)%ROLES
        if f:g[f]=g[e]-u[e]
        visited.add(e)
        e=f
    assert len(visited)==ROLES and e==0
    out=[]
    for e in range(ROLES):
        t=np.stack([g[e],g[(e+5)%ROLES]])
        b=2.*np.array([1.,-1.])[:,None,None]*t[None]
        h=scaled[e].reshape(2,2,-1)-b
        a=h.mean(1,keepdims=True)
        d=h.mean(0,keepdims=True)-h.mean((0,1))
        out.append((a+b+d).reshape(4,-1))
    err=abs(np.stack(out)-scaled).max()
    return err


def envelope(z):
    x=signed(z)
    lo,w=dual(x)
    hi,v=primal(x)
    assert -.000001<hi-lo<.000001
    ratio=0.;fit=-1.
    if hi<1.e-7:
        ratio,err,v=positive(x)
        fit=recover(z,v)
        assert fit<5.e-6
    return lo,hi,ratio,fit


def certain(x,j):
    n=len(x)
    return (x>=x[np.arange(n),j,None]).sum(1)==1


def pair(x,j):
    return certain(x,j)&certain(-x,j+14)


def unordered(x,j):
    return pair(x,j)|pair(-x,j)


def support(x,j):
    n=len(j)
    w=np.minimum(x[np.arange(n),j],x[np.arange(n),j+14])
    return np.sum(x>=w[:,None],axis=-1)==2


def leverage(z):
    x=z-z.mean(-1,keepdims=True)
    rows=np.linalg.pinv(x,rcond=1.e-12)
    return np.einsum("nik,nki->ni",rows,x)


def synthetic():
    r=np.random.default_rng(81507)
    ok=0
    for _ in range(18):
        a=r.normal(size=(ROLES,2,1,28))
        b=r.normal(size=(ROLES,2,28))
        d=r.normal(size=(ROLES,1,2,28))
        layer=np.stack([b,np.roll(b,-5,axis=0)],axis=2)
        clean=(a+layer+d).reshape(ROLES,4,28)
        u=(clean*S[:,None]).mean(1)
        assert abs(u.mean(0)).max()<1.e-10
        scale=np.exp(.9*r.normal(size=(ROLES,4,1)))
        y=scale*clean+10*r.normal(size=(ROLES,4,1))
        assert np.allclose(leverage(y),leverage(clean),atol=1.e-9)
        mixing=r.normal(size=(ROLES,4,4))
        assert np.allclose(leverage(mixing@y),leverage(clean),atol=1.e-8)
        lo,hi,ratio,fit=envelope(y)
        assert hi<1.e-7 and ratio>1.e-4 and fit<1.e-6
        # Removing one edge permits a potential representation of arbitrary residual U.
        rand=r.normal(size=(ROLES,4,28))
        rand[-1]=0.
        e=sum((rand*S[:,None]).mean(1))
        rand[-1]=-S[:,None]*e
        assert recover(rand,np.full(48,1./48)*abs(rand-rand.mean(-1,keepdims=True)).sum(-1).ravel())<1.e-8
        sign=S[:,None]*(np.eye(28)[0]-np.eye(28)[1])
        hard=clean+20*sign
        lo,hi,ratio,fit=envelope(hard)
        assert lo>.01 and hi-lo<1.e-7 and fit<0.
        ok+=1
    print("synthetic blocks",ok,"all positive null, open chain, basis changes and separated alternatives checked")


def read(folder):
    raw=(folder/"bindings.json").read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests["rows"])
    saved=folder/"scored.npz"
    assert digest(saved.read_bytes())=="9dec57cfda2eb4eff375c2ee5e08a77c6e803f2c2b0ab98937f1a722e4f36e1e"
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc["stats"]
        labels=doc["methods"].tolist()
    assert all(tuple(x)==(e,t,a) for x,(e,t,a) in zip(groups,((i,j,h) for i in range(12)
                     for j in range(4) for h in range(14))))
    result=[];detail=[]
    names=["raw@8","raw@10","az@8","raw@6","raw@7","raw@9","raw@11","raw@12","early@8","feedback@8"]
    for name in names:
        z=scores[labels.index(name),index][:,:,6:].astype("d")
        x=z-z.mean(axis=-1,keepdims=True)
        j=groups[:,2]
        u=(x*S[:,None]).mean(1)
        ordinary=unordered(u,j)
        ids=support(leverage(z),j)
        std=support(x.std(1),j)
        summary=dict(method=name,n=len(j),ord=pair(u,j).sum(),unordered=ordinary.sum(),leverage=ids.sum(),
                    spread=std.sum(),only_leverage=(ids&~ordinary).sum(),only_u=(~ids&ordinary).sum(),
                    near=bool(ids.sum()>=ordinary.sum()-.05*len(j)))
        js=np.tile(np.arange(14),4)
        for t,h in [("raw",x),("unit",gauge(x))]:
            parts=(h*S[:,None]).mean(1).reshape(12,56,28)
            avg=parts.mean(0)
            ratio=12*(avg**2).sum(1)/(parts**2).sum((0,2))
            assert min(ratio)>=0 and max(ratio)<=1.+1.e-10
            # Best potential fit removes the zero-mean part on a single full cycle.
            summary[t+"_correct"]=pair(avg,js).sum()
            summary[t+"_ratio"]=float(np.mean(ratio))
            summary[t+"_aggregate"]=float(12*(avg**2).sum()/(parts**2).sum())
        margins=[]
        for i,k in enumerate(z.reshape(12,56,4,28).transpose(1,0,2,3)):
            low,high,r,fit=envelope(k)
            detail.append(dict(method=name,frame=i//14,pair=i%14,lower=low,upper=high,
                               min_fraction=r,fit_error=fit))
            margins.append([low,high,r])
        lo,hi,ratio=np.array(margins).T
        summary.update(detached=int((lo>=EPS).sum()),nonzero=int((lo>=1.e-6).sum()),
            median_margin=float(np.median(lo)),maximum_gap=float((hi-lo).max()),
            positive=int((ratio>=1.e-6).sum()))
        result.append(summary)
        print(summary,flush=True)
    write("bk-cycle.csv",result)
    write("bk-cycle-detail.csv",detail)


if __name__=="__main__":
    synthetic()
    if len(sys.argv)>1:read(Path(sys.argv[1]))
