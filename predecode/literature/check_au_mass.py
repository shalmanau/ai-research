"""Conditional alternative probability bounds from four (KL,NLL) pairs. No logits required."""
import numpy as np
from pathlib import Path
import csv,sys
from check_au_interaction import HERE,from_aq,from_au,mixed

A=(.99,.90,.75,.50)
THETA=(0.,np.log(1.1),np.log(2.))
GUARD=1.e-8
def logit_nll(n):
    with np.errstate(divide='ignore'):
        return -n-np.log(-np.expm1(-n))

def bern(t,n):
    # Bernoulli KL, where t,n are negative logs of the respective positive probabilities.
    p=np.exp(-t)
    d=-np.expm1(-t)
    with np.errstate(divide='ignore'):
        return p*(n-t)+d*(np.log(d)-np.log(-np.expm1(-n)))

def divergence(a,z):
    # d(a || a exp z) for log-ratios z
    with np.errstate(divide='ignore',invalid='ignore'):
        return -a*z-(1-a)*np.log1p((-a/(1-a))*np.expm1(z))

def bounds(a,D):
    # Outward brackets on both roots. D is nonnegative.
    assert np.isfinite(D).all() and (D>=0).all() and 0<a<1
    lower=np.stack([((1-a)*np.log1p(-a)-D)/a,np.full_like(D,-np.log(a))])
    inside=np.zeros_like(lower)
    for i in range(52):
        m=(lower+inside)*.5
        ok=divergence(a,m)<=D
        inside=np.where(ok,m,inside)
        lower=np.where(ok,lower,m)
    return lower[0]-1.e-11,lower[1]+1.e-11

def score(k,n,t,err):
    # Corners 00,10,01,11. Assume 1-p >= .01 at recorded values.
    assert k.shape==n.shape==(4,len(t)) and t.min()>.01 and err<=.001
    low=logit_nll(n+err)
    high=logit_nll(np.maximum(0,n-err))
    pos=low[0]+low[3]-high[1]-high[2]
    neg=low[1]+low[2]-high[0]-high[3]
    plus=t+err<n-err
    minus=n+err<t-err
    min_bern=np.where(plus,bern(t+err,np.maximum(n-err,0)),
                        np.where(minus,bern(t-err,n+err),0))
    num=k+err-min_bern
    valid=(num>=-1.e-10).all(0)&(n>0).all(0)
    d=(np.maximum(0,num)/(-np.expm1(-t+err)))
    d[:,~valid]=0.
    seats=[]
    for a in A:
        l,u=bounds(a,d)
        forward=pos-u[0]-u[3]+l[1]+l[2]
        backward=neg-u[1]-u[2]+l[0]+l[3]
        gap=np.maximum(forward,backward)
        gap[~valid]=-np.inf
        seats.append(gap)
    result=np.stack(seats)
    assert np.all(result[1:]<=result[:-1]+1.e-6)
    return result,valid
def summarize(group,panel,k,n,t):
    use=(-np.expm1(-t))>=.01
    raw=k[:,use],n[:,use],t[use]
    rows=[]
    for err in (0.,.001):
        r,valid=score(*raw,err)
        for i,a in enumerate(A):
            chosen=r[i,:,None]>np.asarray(THETA)[None,:]+GUARD
            counts=chosen.sum(0)
            rates=chosen.mean(0)
            record=dict(group=group,panel=panel,eps=err,min_mass=round(1-a,4),total=t.size,
                  kept=int(use.sum()),invalid_counted_as_failure=int((~valid).sum()),positive=int(counts[0]),
                  gt11=int(counts[1]),gt2=int(counts[2]),frac_positive=rates[0],frac_gt11=rates[1],frac_gt2=rates[2])
            rows.append(record)
            if panel=='F,R':print(group,panel,err,round(1-a,4),counts.tolist(),np.round(rates,4).tolist(),int((~valid).sum()))
    return rows

def synthetic():
    r=np.random.default_rng(550178)
    cases=0;worst=0.
    def lp(x):return x-np.logaddexp.reduce(x,axis=-1,keepdims=True)
    for v in [2,3,7,31,257,1001]:
        t=lp(.9*r.normal(size=(192,v)))
        z=lp(t[None]+.9*r.normal(size=(4,192,v)))
        p=np.exp(t);q=np.exp(z)
        n=-z[:,:,0];k=(p*(t-z)).sum(-1)
        assert np.min(1-p[:,0])>=.01
        L=lp(t[:,1:]);M=lp(z[:,:,1:]);D=(np.exp(L)*(L-M)).sum(-1)
        expected=(k-bern(-t[:,0],n))/(1-p[:,0])
        worst=max(worst,float(abs(expected-D).max()))
        assert np.max(abs(expected-D))<1.e-9
        actual=mixed(z[:,:,:1]-z[:,:,1:])
        S=mixed(logit_nll(n))
        signed=actual*np.sign(S[:,None])
        trial,b=score(k,n,-t[:,0],0.)
        assert b.all()
        # A nonpositive gap makes no assertion for theta>=0.
        assert np.all(trial.max(0)<=np.maximum(0.,signed.max(1))+1.e-9)
        for i,a in enumerate(A):
            for threshold in THETA:
                condition=trial[i]>threshold+GUARD
                mass=((signed>threshold)*np.exp(L)).sum(1)
                assert np.all(mass[condition]>1-a-1.e-10)
            cases+=len(n[0])
        # Perturb each observable, then reconstruct on its uncertainty interval.
        err=.001
        k2=k+r.uniform(-err,err,k.shape);n2=n+r.uniform(-err,err,n.shape);t2=-t[:,0]+r.uniform(-err,err,len(t))
        safe,valid=score(k2,n2,t2,err)
        assert (safe<=trial+GUARD).all()
    # Explicit simultaneous extremizers on two alternative classes.
    count=0
    for a in A:
        D=r.uniform(.0005,.03,size=(4,120))
        l,u=bounds(a,D)
        ratios=np.stack([u[0],l[1],l[2],u[3]])
        prob=a*np.exp(ratios)
        err=abs(divergence(a,ratios)-D)
        assert err.max()<1.e-8
        F=mixed(ratios)
        S=F+.25
        B=S[None]-mixed(np.stack([np.log(prob),np.log1p(-prob)],-1)).T
        assert np.max(abs(B[0]-.25))<1.e-9 and (B[1]>.25).all()
        count+=len(F)
    print('synthetic distributions',cases,'max KL residual error',worst,'extremal equalities',count)

if __name__=='__main__':
    synthetic()
    for arg in sys.argv[1:]:
        if arg=='smoke':
            list(from_au(HERE.parent/'reports/native/lock-smoke',True,summarize));continue
        if arg.startswith('au:'):
            prefix='au';groups=from_au(Path(arg[3:]),evaluate=summarize)
        else:
            assert arg in ('pg','validation')
            prefix='aq-'+arg;groups=from_aq(arg,evaluate=summarize)
        rows=[row for group in groups for row in group]
        with (HERE/(prefix+'-mass.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
