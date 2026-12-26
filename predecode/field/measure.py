"""Public-data lab for device assignment and orientation with no matched people."""
from windows import *
from dataclasses import dataclass
from functools import lru_cache
import itertools
from scipy.optimize import linear_sum_assignment
@dataclass
class Moment:
    name:str
    n:int
    mu:np.ndarray # sensor, modality, xyz
    C:np.ndarray  # [sensor, modality, xyz]^2
    def move(self,p,R):
        # x'[i] = x[p[i]] @ R[i]
        n=9
        m=np.einsum('ika,iab->ikb',self.mu[p],R)
        c=self.C.reshape(n,2,3,n,2,3)[p][:,:,:,p]
        c=np.einsum('ikajlb,iac,jbd->ikcjld',c,R,R,optimize=True)
        return Moment(self.name,self.n,m,c.reshape(54,54))
    @property
    def cc(self):return self.C.reshape(9,2,3,9,2,3).transpose(1,4,0,3,2,5)
    @property
    def aa(self):return self.cc[0,0,IDS,IDS]
    @property
    def gg(self):return self.cc[1,1,IDS,IDS]
    @property
    def grav(self):return self.mu[:,0]
def measure(x,key):
    xx=x.reshape(len(x),54).astype('d')
    return Moment(key,len(x),xx.mean(0).reshape(9,2,3),np.cov(xx.T,ddof=0))
def school(vals,pooled=True):
    w=np.array([v.n for v in vals],float) if pooled else np.ones(len(vals))
    w/=w.sum()
    mu=sum(z*v.mu for z,v in zip(w,vals))
    c=sum(z*v.C for z,v in zip(w,vals))
    if pooled:
        for v,z in zip(vals,w):c+=z*np.outer(v.mu-mu,v.mu-mu)
    return Moment(vals[0].name,sum(v.n for v in vals),mu,c)
def single(subject,condition,mode='split',key='level',lag=5,recache=False):
    keypath=root/f'm-{subject}-{condition}-{mode}-{key}-{lag}.npz'
    if keypath.exists() and not recache:
        with np.load(keypath) as z:return Moment(key,int(z['n']),z['mu'],z['C'])
    x,good=calibrate(subject,condition,mode)
    if key!='level':
        ok=np.lib.stride_tricks.sliding_window_view(good,lag).all(-1)
        if key=='diff':x=(x[lag:]-x[:-lag])[ok]
        elif key=='smooth':x=(x[lag:]+x[:-lag])[ok]*.5
        else:raise KeyError(key)
    msg=measure(x,key)
    np.savez(keypath,n=msg.n,mu=msg.mu,C=msg.C)
    return msg
def references(fold,*args,pooled=True,**kw):
    return school([single(i,'ideal',*args,**kw) for i in source_ids(fold)],pooled)
def rig(i,scenario,seed=71342):
    rng=np.random.default_rng(seed+i)
    p=IDS if scenario=='open' else rng.permutation(9)
    R=np.tile(np.eye(3),(9,1,1))
    if scenario=='random':R=project3(rng.normal(size=R.shape))
    elif scenario not in ('open','hidden'):raise KeyError(scenario)
    return p.copy(),R
def project3(x):
    u,s,v=np.linalg.svd(x)
    u[...,:,-1]*=np.linalg.det(u@v)[...,None]
    return u@v
def q24():
    q=[]
    for p in itertools.permutations(range(3)):
        for s in itertools.product([-1,1],repeat=3):
            r=np.eye(3)[list(p)]*np.array(s)[None]
            if np.linalg.det(r)>0:q.append(r)
    assert len(q)==24
    return np.stack(q)
Q=q24()
def cost24(a,b):
    # Q maps b (columns) back to a. With row vectors, invert by using Q.T.
    m=b.grav[None,:,None,:]@Q.transpose(0,2,1)[:,None]
    dg=m[:,:,0][None]-a.grav[:,None,None]
    z=(dg*dg).sum(-1)/(a.grav**2).sum(-1)[:,None,None]
    for x,y in [(a.aa,b.aa),(a.gg,b.gg)]:
        v=Q[:,None]@y[None]@Q.transpose(0,2,1)[:,None]
        z+=((x[:,None,None]-v[None])**2).sum((-2,-1))/(x**2).sum((-2,-1))[:,None,None]
    return z.transpose(0,2,1) # source, target, rotation
def refit(a,b,known=True):
    c=cost24(a,b)
    p=IDS if known else linear_sum_assignment(c.min(2))[1]
    return p,Q[c[IDS,p].argmin(1)]
def wire(x,p,R):
    return (x[...,p,:,:]@R.astype(x.dtype))
def applymap(x,p,U):
    return wire(x,p,U.swapaxes(-1,-2))
def check():
    rng=np.random.default_rng(5153)
    x=rng.normal(size=(500,9,2,3))+rng.normal(size=(9,2,3))
    x=x@rng.normal(size=(9,3,3))
    p=rng.permutation(9);R=Q[rng.integers(24,size=9)]
    y=wire(x,p,R)
    a=measure(x,'level');b=measure(y,'level')
    a1=a.move(p,R)
    assert np.allclose(a1.C,b.C) and np.allclose(a1.mu,b.mu)
    v=refit(a,b,False)
    assert np.array_equal(v[0],np.argsort(p)) and np.allclose(x,applymap(y,*v))
    A=school([measure(x[:300],'level'),measure(x[300:],'level')])
    assert np.allclose(A.C,a.C) and np.allclose(A.mu,a.mu)
    print('known Q24, unknown Q24 and pooling: OK',flush=True)
if __name__=='__main__':
    check()
    for key in ('level','diff'):
        for i in range(1,18):
            a=single(i,'ideal',key=key)
            print('ideal',i,key,a.n,flush=True)
        for i in GROUPS[0]:
            a=single(i,'self',key=key)
            print('dev',i,key,a.n,flush=True)
