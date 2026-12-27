"""Randomness coupled on each output position. No target information is used to order a draft."""
from pathlib import Path
import numpy as np
import hashlib,sys,math

def stream(label,pos,kind):
    st=hashlib.sha256(f'CK-v1/{label}/{pos}/{kind}'.encode()).digest()[:16]
    return np.random.Generator(np.random.PCG64(int.from_bytes(st,'little')))
def clocks(label,pos,dim):
    return stream(label,pos,'common').standard_exponential(dim)
def probability(a,temperature=.8):
    z=a.astype(np.float64,copy=False)
    u=np.exp((z-z.max())/temperature)
    assert np.min(u)>0 and np.isfinite(u).all()
    return u/u.sum()
def before(scores,i):
    v=scores[i]
    return min(65,1+int(np.count_nonzero(scores<v))+int(np.count_nonzero(scores[:i]==v)))
def gls(label,pos,e,q,k=4):
    # Conditional on the scaled minimum e, its colour is uniform. All other
    # exponential excesses are fresh. This reproduces simultaneous GLS lists.
    r=stream(label,pos,'GLS-'+str(k))
    loc=r.integers(0,k,len(e),dtype=np.int16)
    picks=[]
    for j in range(k):
        inc=r.standard_exponential(len(e))
        inc[loc==j]=0
        picks.append(int(((e/k+inc)/q).argmin()))
    return picks
def compare(label,pos,a,b,temp=.8,extra=True):
    p=probability(a,temp);q=probability(b,temp)
    assert p.shape==q.shape and len(p)>0
    e=clocks(label,pos,len(p))
    y=int((e/p).argmin())
    times=e/q
    rank=before(times,y)
    # Poisson arrival list: first time for each type is fixed. Before t all
    # additional occurrences are a Poisson variable of the displayed mean.
    count=65
    if rank<=64:
        before_time=np.maximum(0,times[y]*q-e)
        before_time[y]=0.
        intensity=before_time.sum()
        # If y has effectively zero mass, avoid overflowing a machine Poisson sampler.
        if intensity<1.e12:count=min(65,rank+int(stream(label,pos,'counts').poisson(intensity)))
        else:
            # Directly sample enough interleavings to settle a censored count.
            count=rank+min(65-rank,int(np.count_nonzero(stream(label,pos,'counts').standard_exponential(65).cumsum()<intensity)))
    ratio=p[y]/q[y]
    alpha=np.maximum(0,ratio*q-p).sum()
    greedy=before(-q,y)
    independent=before(stream(label,pos,'other').standard_exponential(len(p))/q,y)
    delta=float(np.abs(p-q).sum()*.5)
    item=dict(r=rank,poisson=count,top=greedy,ind=independent,tv=delta,cond=float(alpha/(1.+alpha)),
              qmax=float(q.max()),pmax=float(p.max()))
    if extra:
        picks=gls(label,pos,e,q,4)
        item['gls4']=int(y in picks)
        item['different4']=len(set(picks))
        item['free4']=int(y in set(picks) or rank<=4)
    assert count>=rank
    return y,item
def bound(delta,k):
    return (1-delta)*(1-(delta/(1+delta))**k)
