"""Path dependence factors and scoring functions. Array axes are batch, lead, knot
or batch, simulation, lead. All real-valued couplings are conditional models.
"""
import numpy as np
from scipy.special import ndtri, stdtr, roots_hermitenorm, eval_hermitenorm, factorial
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

LEVELS=np.r_[.01,np.arange(1,20)/20,.99]
KNOTS=ndtri(LEVELS)

def interpolate(q,z):
    """Piecewise affine quantile function taking normal scores, with linear tails.
    q is (n,h,k) and z is (n,h,m) or broadcasts to those first two dimensions.
    """
    ix=np.clip(np.searchsorted(KNOTS,z,side='right')-1,0,len(KNOTS)-2)
    a=np.take_along_axis(q,ix,axis=-1)
    b=np.take_along_axis(q,ix+1,axis=-1)
    return a+(b-a)*((z-KNOTS[ix])/(KNOTS[ix+1]-KNOTS[ix]))

def width(q):
    k=np.array([15,18,19])
    return ((q[...,k]-q[...,20-k])/(2*KNOTS[k])).mean(axis=-1)

def target_adj(q,d):
    s=width(q); x=s[:,:-1]; y=s[:,1:]; z=width(d)[:,1:]
    m=np.maximum(np.maximum(x,y),z)
    m=np.where(m>0,m,1.)
    x=x/m; y=y/m; z=z/m
    return np.clip((x*x+y*y-z*z)/(2*x*y+1e-9),-.99,.999)

def hermite(q,degree=12,order=64):
    x,w=roots_hermitenorm(order); w=w/w.sum()
    # Subtract a measured median for numerical stability.
    v=interpolate(q-q[...,10:11],x[None,None,:])
    v-=np.sum(v*w,axis=-1,keepdims=True)
    sigma=np.sqrt((v*v)@w)
    k=np.arange(1,degree+1)
    basis=eval_hermitenorm(k,x[:,None])/np.sqrt(factorial(k))
    coeff=(v*w)@basis
    return coeff/np.where(sigma>0,sigma,1)[...,None],sigma

def norta_adj(q,targ):
    """Eq. 7 and Appendix B of arXiv:2612.23306. The final copula is t_8."""
    coeff,sigma=hermite(q)
    prod=coeff[:,:-1]*coeff[:,1:]
    low=np.where(targ<0,-.99,0.)
    high=np.where(targ<0,0.,.999)
    for _ in range(20):
        mid=(low+high)*.5
        v=np.zeros_like(mid)
        for k in range(prod.shape[-1]-1,-1,-1):v=(v+prod[...,k])*mid
        less=(v<targ)
        low=np.where(less,mid,low)
        high=np.where(less,high,mid)
    ok=(sigma[:,:-1]>0)&(sigma[:,1:]>0)
    return np.where(ok,(low+high)*.5,targ)

def lag1(x,rank=False):
    if rank:x=rankdata(x,axis=1)
    left,right=x[:,:-1],x[:,1:]
    left=left-left.mean(1,keepdims=True); right=right-right.mean(1,keepdims=True)
    den=np.linalg.norm(left,axis=1)*np.linalg.norm(right,axis=1)
    return np.clip(np.divide(np.sum(left*right,axis=1),den,out=np.zeros_like(den),where=den>0),-.99,.999)

def markov(rho):
    """Unit row-norm, lower triangular Gaussian chain factor."""
    n,h=rho.shape; h+=1
    a=np.zeros((n,h,h))
    a[:,0,0]=1.
    for i in range(1,h):
        r=rho[:,i-1,None]
        a[:,i,:i]=a[:,i-1,:i]*r
        a[:,i,i]=np.sqrt(np.maximum(0.,1.-r[:,0]**2))
    return a

def response(data,mode='append'):
    if mode=='append':
        diff=np.sort(data['hi'],axis=-1)[:,:-1,10]-np.sort(data['lo'],axis=-1)[:,:-1,10]
        gap=data['upper']-data['lower']
    elif mode=='observed':
        diff=np.sort(data['plus'],axis=-1)[:,:-1,10]-np.sort(data['minus'],axis=-1)[:,:-1,10]
        gap=2*data['delta']
    elif mode=='one_sided':
        diff=np.sort(data['hi'],axis=-1)[:,:-1,10]-np.sort(data['q'],axis=-1)[:,1:,10]
        gap=data['upper']-np.sort(data['q'],axis=-1)[:,0,10]
    else: raise ValueError(mode)
    psi=np.divide(diff,gap[:,None],out=np.zeros_like(diff,dtype=float),where=gap[:,None]>1e-8)
    return np.c_[np.ones(len(gap)),psi]

def normalize_rows(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)

def innovations(psi):
    ix=np.arange(psi.shape[1])
    lag=ix[:,None]-ix
    return normalize_rows(psi[:,lag]*(lag>=0)[None])

def factors(data,seed=411):
    q,d,x=(np.asarray(data[k],dtype=float) for k in ('q','d','x'))
    q=np.sort(q,axis=-1);d=np.sort(d,axis=-1)
    n,h=q.shape[:2]
    base_r=target_adj(q,d)
    cal=norta_adj(q,base_r)
    psi=response(data)
    rng=np.random.default_rng(seed)
    perm=psi.copy()
    perm[:,1:]=rng.permuted(psi[:,1:],axis=-1)
    f={'ask_twice':markov(cal),'response':innovations(psi),
       'observed':innovations(response(data,'observed')),
       'one_sided':innovations(response(data,'one_sided')),
       'shuffled':innovations(perm),'iid':np.broadcast_to(np.eye(h),(n,h,h))}
    for key,rank in [('history',False),('rank',True)]:
        f[key]=markov(np.tile(lag1(x,rank)[:,None],(1,h-1)))
    return f

def sample(q,context,factor,eps,chi):
    latent=eps@factor.transpose(0,2,1)
    if chi is not None:
        latent=ndtri(np.clip(stdtr(8,latent/np.sqrt(chi/8)),1e-14,1-1e-14))
    raw=interpolate(q,latent.transpose(0,2,1)).transpose(0,2,1)
    width=np.ptp(context,axis=1)*3.
    return np.clip(raw,(context.min(1)-width)[:,None,None],(context.max(1)+width)[:,None,None])

def crps(samples,truth):
    m=samples.shape[1]
    weight=(2*np.arange(m)+1-m)/m
    return np.mean(np.abs(samples-truth[:,None])-np.sort(samples,axis=1)*weight,axis=1)

def scores(paths,y,energy=True):
    """Empirical finite ensemble scores. Same path count for all methods.
    Energy uses Euclidean RMS distances. Variogram p=.5 averages all lead pairs.
    """
    n,m,h=paths.shape
    out={}
    for name,fn in [('sum',lambda x:x.sum(-1)),('max',lambda x:x.max(-1)),
                    ('ramp',lambda x:np.abs(np.diff(x,axis=-1)).max(-1))]:
        out[name]=crps(fn(paths),fn(y))
    if energy:
        term=np.mean(np.linalg.norm(paths-y[:,None],axis=-1),axis=1)
        out['energy']=(term-np.array([pdist(p).sum() for p in paths])/m**2)/np.sqrt(h)
    total=0.; near=0.
    for lag in range(1,h):
        v=np.sqrt(np.abs(paths[...,lag:]-paths[...,:-lag])).mean(1)
        tr=np.sqrt(np.abs(y[...,lag:]-y[...,:-lag]))
        w=((v-tr)**2).sum(-1)
        total+=w
        if lag==1: near=w/(h-1)
    out.update(variogram=total/(h*(h-1)/2),adjacent=near)
    return out
