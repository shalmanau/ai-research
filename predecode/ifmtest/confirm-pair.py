"""Two simultaneous log-odds certificates using only aggregate metrics and two top-1 bits.
No labels or logits are read. Run confirm-analysis.py first on the same archive.
"""
import csv
import json
import os
from pathlib import Path
from runpy import run_path
import sys
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
from scipy.special import xlogy

HOME = Path(__file__).resolve().parent
MODULE = run_path(str(HOME / "confirm-channel.py"))
SIG = np.array([1.,-1.,-1.,1.])[:,None]
SEED = 51446132
GUARD = 1.e-7
SLACK = 1.e-10
BINS = 4


def bern(x):
    return -xlogy(x,x)-xlogy(1.-x,1.-x)


def kber(x,y):
    with np.errstate(divide="ignore",invalid="ignore"):
        return xlogy(x,x/y)+xlogy(1.-x,(1.-x)/(1.-y))


def entropy_interval(pl,ph,E,Re,m):
    """E=raw H teacher with |error|<=Re. Conditional entropy of all m alternatives."""
    least=np.minimum(bern(pl),bern(ph))
    most=bern(np.clip(.5,pl,ph))
    low=np.maximum(0.,(E-Re-most)/(1.-pl)-SLACK)
    high=np.minimum(np.log(m),(E+Re-least)/(1.-ph)+SLACK)
    return low,high


def peak_range(low,high,m):
    """Conditional entropy in [low,high] implies max entry in [a,b]."""
    a0=np.full_like(high,1./m)
    # Minimum possible entropy given maximum a in [1/(k+1),1/k] is attained
    # by k atoms of size a, one of size 1-ka and zeros elsewhere (concavity).
    k=np.maximum(1.,np.minimum(m-1.,np.floor(np.exp(high)) ))
    lo,hi=1./(k+1.),1./k
    for _ in range(32):
        mid=(lo+hi)*.5
        h=-k*xlogy(mid,mid)-xlogy(1.-k*mid,1.-k*mid)
        left=h>high
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    a=np.maximum(a0,lo-SLACK)
    # Maximum entropy given maximum a puts remaining mass on m-1 equal atoms.
    lo,hi=a0.copy(),np.ones_like(low)
    for _ in range(32):
        mid=(lo+hi)*.5
        h=bern(mid)+(1.-mid)*np.log(m-1.)
        left=h>=low
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return a,np.minimum(1.,hi+SLACK)


def log_floor(r,K):
    """For y>=r and KL(Ber(y)||Ber(s))<=K, return lower bound on log s."""
    r=np.broadcast_to(r,K.shape)
    # If s<r the divergence is smallest at y=r. Set x=log(r/s).
    tiny=r<=1.e-14
    r=np.where(tiny,1.,r)
    lo=np.zeros_like(K)
    base=xlogy(1.-r,1.-r)
    hi=(K-base)/r+SLACK
    for _ in range(35):
        mid=(lo+hi)*.5
        value=r*mid+base-xlogy(1.-r,1.-r*np.exp(-mid))
        left=value<K
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return np.where(tiny,-np.inf,np.log(r)-hi-SLACK)


def distance(alo,ahi,blo,bhi):
    """L-infinity distance to convex hull of axis-aligned signed rectangles.
    Inputs already signed. Dual test with l1 norm bounded by one.
    """
    assert alo.ndim==2 and alo.shape[0]==4
    x=np.maximum(0.,np.maximum(alo.min(0),-ahi.max(0)))
    y=np.maximum(0.,np.maximum(blo.min(0),-bhi.max(0)))
    best=np.maximum(x,y)
    for a in [alo,-ahi]:
        for b in [blo,-bhi]:
            # On one face of the l1 ball maximize min_j b_j + t (a_j-b_j).
            slope=a-b
            for i in range(4):
                for j in range(i):
                    dif=slope[i]-slope[j]
                    t=np.divide(b[j]-b[i],dif,out=np.zeros_like(dif),where=dif!=0.)
                    t=np.clip(t,0.,1.)
                    best=np.maximum(best,np.min(t*a+(1.-t)*b,axis=0))
    return np.stack([x,y,best])


def projection(d,err,E,Re,pl,ph):
    lo=SIG*(d+E)-(2.*err+Re+SLACK)
    hi=SIG*(d+E)+(2.*err+Re+SLACK)
    return np.minimum(lo/(1.-pl),lo/(1.-ph)),np.maximum(hi/(1.-pl),hi/(1.-ph))


def g(x):
    return x+np.log(-np.expm1(-x))


def renyi_peak(glo,ghi,temps,err,m):
    # For q(y) at inverse temperature c, sum s_i^c=(exp N(c)-1)/(exp N(1)-1)^c.
    peak=np.full_like(glo,1./m)
    for j,(c,nc) in temps.items():
        if abs(1.-c)<1.e-5:
            continue
        if c<1.:
            hi=(g(nc+err)-c*glo[j])/(1.-c)
        else:
            with np.errstate(divide="ignore"):
                hi=(g(np.maximum(0.,nc-err))-c*ghi[j])/(1.-c)
        peak[j]=np.maximum(peak[j],np.exp(-hi)-SLACK)
    return np.minimum(peak,1.-SLACK)


def score(E,Re,t,truth,corners,temps,m,err,bins=BINS):
    """Rows are i.i.d. synthetic examples, or arbitrary token positions.
    Return per-row distances for scalar-only, alternative-only, joint and hard XOR.
    """
    k,n=corners[...,3],corners[...,2]
    match=corners[...,0].astype(bool)
    wins=corners[...,1].astype(bool)
    t_wins=match & ~truth
    xor=((wins[0]&wins[3]&t_wins[1]&t_wins[2])|(t_wins[0]&t_wins[3]&wins[1]&wins[2]))
    assert not (wins & t_wins).any()
    pl,ph=np.exp(-t-err),np.exp(-t+err)
    assert (ph<1.).all()
    alo,ahi=projection(k-n,err,E,Re,pl,ph)
    x=np.maximum(0.,np.maximum(alo.min(0),-ahi.max(0)))
    # Very low NLL can make one log interval unbounded. Retain the scalar bound.
    bad=(n<=err+1.e-11).any(0)
    good=~bad
    n0=np.maximum(n,err+1.e-11)
    ql,qh=np.exp(-n0-err),np.exp(-n0+err)
    glo,ghi=g(n0-err),g(n0+err)
    least=np.where(ph<ql,kber(ph,ql),np.where(qh<pl,kber(pl,qh),0.))
    K=(k+err-least)/(1.-ph)+SLACK
    low,high=entropy_interval(pl,ph,E,Re,m)
    a,b=peak_range(low,high,m)
    a=np.where(truth,a,np.maximum(a,pl/(1.-pl)-SLACK))
    b=np.where(truth,np.minimum(b,ph/(1.-ph)+SLACK),b)
    peak=renyi_peak(glo,ghi,temps,err,m)
    # t_wins implies t maximizes s. A third winner implies t below that maximum.
    kw=(~truth)&(~wins)&(~t_wins)
    # b_j= -log(exp N_j - 1) -log s_j(t); wins/t_wins constrain its sign.
    lb=np.where(wins,0.,-np.inf)
    lb=np.maximum(lb,np.where(kw,-ghi-np.log(np.minimum(.5,1.-peak)),-np.inf))
    ub=np.where(t_wins,np.minimum(0.,-glo-np.log(peak)),np.inf)
    good &= (low<=high)&(a<=b)&(K.min(0)>=0.)
    # If flag and metrics are inconsistent up to the tolerance, do not claim a new certificate.
    K=np.maximum(K,0.)
    a,b=np.clip(a,1./m,1.),np.clip(b,1./m,1.)
    best=np.full((3,len(t)),np.inf)
    for i in range(bins):
        start=a+(b-a)*i/bins
        end=a+(b-a)*(i+1)/bins
        # r_t in [start,end] implies lower log(s_t); complement bounds upper.
        logs=log_floor(start,K)
        log1=log_floor(1.-end,K)
        lower=np.maximum(lb,-ghi-np.log(-np.expm1(log1))-SLACK)
        upper=np.minimum(ub,-glo-logs+SLACK)
        sn=np.minimum(lower*SIG,upper*SIG)
        sx=np.maximum(lower*SIG,upper*SIG)
        ok=good & (lower<=upper).all(0)
        values=distance(alo,ahi,sn,sx)
        best=np.minimum(best,np.where(ok,values,np.inf))
    viable=np.isfinite(best[2])
    best[:,~viable]=np.array([x[~viable],np.zeros((~viable).sum()),x[~viable]])
    assert np.max(abs(best[0]-x))<SLACK
    return best[0],best[1],best[2],xor,viable


def analyze(folder,bins=4):
    MODULE["VERIFY"]["verify"](folder)
    temp=json.loads((folder/"temperature.json").read_text())
    rows=[]
    rng=np.random.default_rng(SEED)
    for name in MODULE["TAGS"]:
        with np.load(folder/(name+".npz"),allow_pickle=False) as rec:
            sc=dict(zip(rec["methods"].tolist(),rec["stats"].astype("d")))
        result,_=MODULE["entropy"](name,sc,temp)
        if result is None:
            continue
        teacher=sc["full4"]
        t=teacher[...,2]
        use=(-np.expm1(-t))>=.01
        E,r=result
        truth=teacher[...,1][use].astype(bool)
        corners=np.stack([sc[key][use] for key in MODULE["CORNERS"]])
        shape=t.shape
        doc=np.nonzero(use)[0]
        draw=rng.multinomial(len(t),np.full(len(t),1./len(t)),size=20000)
        weights=draw @ np.bincount(doc,minlength=len(t))
        temps={i:(temp[key]["inv"],sc[key+"_T"][...,2][use]) for i,key in enumerate(MODULE["CORNERS"])
               if key in temp}
        for err in (0.,.001):
            x,y,z,xor,ok=score(E[use],r*err,t[use],truth,corners,temps,250623,err,bins)
            print(name,"err",err,"retained",use.sum(),"usable",ok.sum(),"max",z.max(),"beats both",np.max(z-np.maximum(x,y)))
            metrics={"XOR":xor,"new_strict":(z>GUARD)&(x<=GUARD),
                     "new_joint":(z>GUARD)&(np.maximum(x,y)<=GUARD),"fallback":~ok}
            for label,v in [("mean",x),("top",y),("joint",z)]:
                metrics[label]=v>GUARD
                metrics[label+"_11"]=v>np.log(1.1)
                metrics[label+"_2"]=v>np.log(2.)
            for label,flag in metrics.items():
                count=np.bincount(doc,weights=flag.astype(float),minlength=len(t))
                pp=(draw @ count)/weights
                low,high=np.quantile(pp,[.025,.975])
                rows.append(dict(group=name,err=err,bins=bins,method=label,docs=len(t),
                                 positive_docs=int((count>0).sum()),positions=len(flag),count=int(flag.sum()),
                                 rate=flag.mean(),lo=low,hi=high))
                if label in ["XOR","new_strict","new_joint","joint"]:
                    print("   ",label,int(flag.sum()),float(flag.mean()))
            i=np.argmax(z-np.maximum(x,y))
            print(name,"best_joint",tuple(a[i] for a in np.nonzero(use)),"signed lower bounds",x[i],y[i],z[i])
    if rows:
        with (HOME/"confirm-pair.csv").open("w",encoding="utf-8",newline="") as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


def synthetic():
    from scipy.optimize import linprog
    from scipy.special import log_softmax
    rng=np.random.default_rng(SEED)
    # Independent primal linear program over 16 corners of four rectangles.
    a,b,c,d=sorted_rows=np.sort(rng.normal(size=(4,4,36)),axis=0)
    a=a+.7
    b=b+.7
    c=c-.4
    d=d-.4
    x,y,f=distance(a,b,c,d)
    assert np.min(f-np.maximum(x,y))>=-1.e-10
    gap=0.
    for i,expected in enumerate(f):
        hull=np.stack([np.concatenate([a[:,i],b[:,i],a[:,i],b[:,i]]),
                       np.concatenate([c[:,i],c[:,i],d[:,i],d[:,i]])])
        mat=np.column_stack([np.vstack([hull,-hull]),-np.ones(4)])
        res=linprog(np.r_[np.zeros(16),1.],A_ub=mat,b_ub=np.zeros(4),A_eq=np.r_[np.ones(16),0.][None],
                    b_eq=np.ones(1),method="highs")
        assert res.success
        gap=max(gap,abs(res.fun-expected))
    assert gap<1.e-8
    print("rectangle LP",len(f),"max gap",gap)
    seen,better,strict,hard,new,additive=0,0,0,0,0,0
    for v in [3,4,8,19,128,1000]:
        n=144
        tlog=rng.normal(size=(n,v))*1.6
        lp=log_softmax(tlog,axis=-1)
        p=np.exp(lp)
        target=-lp[:,0]
        truth=lp.argmax(-1)==0
        alt=lp[:,1:].argmax(-1)+1
        H=-(p*lp).sum(-1)
        m=v-1
        r=np.exp(log_softmax(lp[:,1:],axis=-1))
        C=-(np.log(r)*r).sum(-1)
        lo,hi=peak_range(C,C,m)
        assert np.min(r.max(-1)-lo)>-1.e-8 and np.min(hi-r.max(-1))>-1.e-8
        for sign in [False,True]:
            logits=rng.normal(size=(4,n,v))*1.3
            if sign:
                logits[3]=logits[1]+logits[2]-logits[0]
                logits/=np.exp(.5*rng.normal(size=(4,n,1)))
            logq=log_softmax(logits,axis=-1)
            pred=logq.argmax(-1)
            k=(p*(lp-logq)).sum(-1)
            nc=-logq[...,0]
            viable=(target>.011)&(nc.min(0)>.0011)
            w=np.stack([lp.argmax(-1)==pred,pred==0,nc,k],-1).astype(float)
            phase=logits[...,:1]-logits[...,1:]
            first=(r*phase).sum(-1)[:,viable]*SIG
            second=phase[:,np.arange(n),alt-1][:,viable]*SIG
            truth_joint=distance(first,first,second,second)
            for err in [0.,.001]:
                temp={}
                for j,ci in [(0,.68),(3,1.51)]:
                    nc_i=-log_softmax(ci*logits[j],axis=-1)[:,0]
                    temp[j]=(ci,(nc_i+rng.uniform(-err,err,n))[viable])
                e=H+rng.uniform(-8*err,8*err,n)
                z=target+rng.uniform(-err,err,n)
                u=w.copy()
                u[...,2:]+=rng.uniform(-err,err,w[...,2:].shape)
                x,y,f,xor,ok=score(e[viable],err*8,z[viable],truth[viable],u[:,viable,:],temp,m,err,bins=3)
                assert ok.all(),(v,sign,err,ok.sum(),len(ok))
                assert np.max(np.stack([x,y,f])-truth_joint)<1.e-6
                assert np.min(f-np.maximum(x,y))>=-1.e-8
                if sign:
                    assert max(f)<1.e-7 and not xor.any()
                    additive+=len(f)
                seen+=len(f)
                better+=int(((f>GUARD)&(x<=GUARD)).sum())
                new+=int(((f>GUARD)&(np.maximum(x,y)<=GUARD)).sum())
                hard+=int(xor.sum())
                strict+=int((f>GUARD).sum())
    assert strict>0 and better>0 and new>0 and hard>0
    print("synthetic summaries",seen,"additive",additive,"false positives",0,
          "joint",strict,"new",better,"joint only",new,"hard XOR",hard)


if __name__=="__main__":
    if "--self-test" in sys.argv:
        synthetic()
    else:
        analyze(Path(sys.argv[1]),bins=BINS)
