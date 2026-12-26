"""Covariance alignment loop. Only square matrices cross this interface."""
from pathlib import Path
import numpy as np,sys,time
from scipy.special import ndtri
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from scipy.linalg import cho_factor,cho_solve
def corr(x):
    y=x.astype('f')
    y-=y.mean(0)
    y/=np.linalg.norm(y,axis=0).clip(min=1.e-6)
    return y.T@y
def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1.e-7)
def unit(x):
    y=x-x.mean(0)
    y-=y.mean(1,keepdims=True)
    return y/y.std().clip(min=1.e-8)
def empirical(z):
    return ndtri((rankdata(z,axis=0)-.5)/len(z)).astype('f')
def sink(x,k=10):
    p=np.exp((x-x.max(1,keepdims=True)).clip(-42,0))
    for j in range(k):
        p/=p.sum(0,keepdims=True);p/=p.sum(1,keepdims=True)
    return p
def normscore(v):
    x=v-v.mean(0);x-=x.mean(1,keepdims=True)
    return x/(x.std(0)*x.std(1,keepdims=True)).clip(min=1.e-12)**.5
def apply_perm(a,b,p):
    return a@p@b.T
def channels(K,lams=(2.,.15)):
    n=len(K)
    I=np.eye(n)
    yield K.copy()
    for lam in lams:
        v=I-lam*cho_solve(cho_factor(K+I*lam),I)
        d=np.sqrt(np.diag(v).clip(min=1.e-6))
        yield (v/d[None,:]/d[:,None]).clip(-1,1).astype('f')
def standardize(g):
    g=g.copy()
    np.fill_diagonal(g,0.)
    g=unit(g)
    np.fill_diagonal(g,0.)
    return normalize(g)
def signature(h):
    x=h.copy()
    np.fill_diagonal(x,0.)
    n=len(x);k=min(n//3,8)
    z=np.sort(x,1)
    cols=np.unique(np.r_[0,1,2,4,8,np.linspace(0,n-1,15).astype('i'),n-1-np.array([1,2,4,8])])
    desc=np.column_stack([z[:,cols],x.mean(1),x.std(1),np.abs(x).mean(1),z[:,:k].mean(1),z[:,-k:].mean(1)])
    D=empirical(desc)
    v=standardize(x)
    w=v*(abs(v)>=np.partition(abs(v),-k,axis=1)[:,[-k]])
    return D,empirical(w@D),empirical(abs(w)@D)
def seeds(A,B):
    values=[]
    for a,b in zip(A,B):
        x,y=signature(a),signature(b)
        s=[]
        for c,d in zip(x,y):
            s.append(unit(c@d.T)+unit(normalize(c)@normalize(d).T))
        values.append(unit(s[0]+.25*s[1]+.25*s[2]))
    return values
def mapping(P):
    return linear_sum_assignment(-P)[1]
def algo(K,H,variant='coarse',steps=24,trace=False):
    a,b=list(channels(K)),list(channels(H))
    s=seeds(a,b)
    names={'raw':0,'mid':1,'fine':2}
    if variant in names:
        j=names[variant];v=s[j];a=[a[j]];b=[b[j]]
    else:v=unit(sum(s))
    A=[standardize(z) for z in a];B=[standardize(z) for z in b]
    p=sink(v)
    if trace:yield 0,p
    for i in range(steps):
        if variant=='coarse': c=[0] if i<4 else [1] if i<10 else [2]
        elif variant=='joint':c=[0,1,2]
        elif variant=='both':c=[0,1] if i<6 else [1,2]
        elif variant=='late':c=[0] if i<8 else [2]
        else:c=[0]
        u=sum(normscore(A[j]@p@B[j].T) for j in c)/len(c)
        p=sink((u+.42*v)*min(4,2+i*.5))
        if trace or i==steps-1:yield i+1,p
def assess(P,u):
    y=P.argmax(1);m=mapping(P)
    return np.mean(u[y]==np.arange(len(u))),np.mean(u[m]==np.arange(len(u)))
