"""Independent postprocessing of the K,V 2×2 intervention. No model or token IDs needed.

First run confirm-analysis.py to verify the immutable source, archive and data split.
Use confirm-channel.py --self-test or confirm-channel.py data/ifmthree/ifm3_results.
"""
import csv
import json
import os
from pathlib import Path
import sys
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
HOME = Path(__file__).resolve().parent
sys.path.insert(0, str(HOME.parent / "literature"))
from check_au_interaction import describe, mixed
from check_au_mass import summarize
from runpy import run_path
VERIFY = run_path(str(HOME / "confirm-analysis.py"))
TAGS = ["books", "wiki", "news"]
CORNERS = ["raw3", "K", "V", "H2"]
INTERVALS = [(4,62), (63,126), (127,254), (255,510)]
EPS = .001
GUARD = 1.e-8
SEED = 440816
NBOOT = 20000


def estimate(d,dc,c):
    assert c > 0 and c != 1
    return (dc-c*d)/(c-1), 2*(1+c)/abs(c-1)


def entropy(tag,score,temp):
    def delta(key):
        return score[key][...,3]-score[key][...,2]
    selected={}
    for key in ["raw3","H2"]:
        c=temp[key]["inv"]
        if c != 1:
            selected[key]=estimate(delta(key),delta(key+"_T"),c)
    if not selected:
        print(tag,"cannot identify entropy")
        return None,None
    key=min(selected,key=lambda s:selected[s][1])
    h,r=selected[key]
    miss=np.maximum(-h,h-np.log(250624))
    rec=dict(group=tag,key=key,c=temp[key]["inv"],uncertainty=r*EPS,
             mean=h.mean(),min=h.min(),max=h.max(),infeasible=int((miss>GUARD).sum()),
             infeasible_robust=int((miss>r*EPS).sum()))
    if len(selected)==2:
        second,rr=selected["H2" if key=="raw3" else "raw3"]
        diff=abs(second-h)
        rec.update(max_disagreement=diff.max(),median_disagreement=np.median(diff),
                   allowed=(rr+r)*EPS,violations=int((diff>(rr+r)*EPS).sum()))
    print("entropy",rec)
    return (h,r),rec


def stats(d,t,h,r,err):
    # d, t are observed D=KL-NLL and teacher NLL. h,r are H and uncertainty/eps.
    signed=np.array([1.,-1.,-1.,1.]).reshape(4,*([1]*t.ndim))
    denom=-np.expm1(-t-err)
    diff=mixed(d)
    robust=np.maximum(abs(diff)-8*err,0.)
    observed=robust/denom
    if h is None:
        return observed,None,None
    v=signed*(d+h)
    offset=err*(r+2.)
    strict=np.maximum(0.,np.maximum(v.min(0),-v.max(0))-offset)/denom
    opponent=np.maximum(0.,-np.sign(diff)*v+offset).sum(0)
    # Minimum max(lambda)/min(lambda) under exact measurements.
    ratio=1.+np.divide(robust,opponent,out=np.where(robust==0,0.,np.inf),where=opponent>0.)
    return observed,strict,ratio


def summarize_slice(tag,result,k,n,t,draw):
    use=(-np.expm1(-t))>=.01
    weights=draw @ use.sum(1)
    assert np.min(weights)>0
    values=[]
    e,r=(None,None) if result is None else result
    for err in (0.,EPS):
        with np.errstate(divide="ignore",invalid="ignore"):
            b,bp,ratio=stats(k-n,t,e,r,err)
        metrics=dict(gt_log2=b>np.log(2.))
        if bp is not None:
            metrics.update(strict=bp>GUARD,strict11=bp>np.log(1.1),strict2=bp>np.log(2.),
                           scale11=ratio>1.1,scale2=ratio>2.)
        for metric,cond in metrics.items():
            individual=(use&cond).sum(1)
            lo,hi=np.quantile((draw @ individual)/weights,[.025,.975])
            values.append(dict(group=tag,eps=err,metric=metric,docs=len(t),selected=int(use.sum()),
                           total=t.size,count=int(individual.sum()),rate=individual.sum()/use.sum(),
                           lo=lo,hi=hi,positive_docs=int((individual>0).sum())))
        if err==EPS and bp is not None:
            # Print the single strongest case using only anonymous position indices.
            i,j=np.unravel_index(np.argmax(np.where(use,bp,-np.inf)),use.shape)
            q=(k[:,i,j]-n[:,i,j]+e[i,j])/(-np.expm1(-t[i,j]))
            print(tag,"best",(i,j),"strict lower",bp[i,j],"angles",np.round(q,6))
    return values


def run(root):
    VERIFY["verify"](root)
    temp=json.loads((root/"temperature.json").read_text())
    out,limits,mass,recovered=[],[],[],[]
    rng=np.random.default_rng(SEED)
    for tag in TAGS:
        with np.load(root/(tag+".npz"),allow_pickle=False) as doc:
            assert int(doc["offset"])==4
            score=dict(zip(doc["methods"].tolist(),doc["stats"].astype("d")))
        result,recover=entropy(tag,score,temp)
        if recover is not None:
            recovered.append(recover)
        t=score["full4"][...,2]
        draw=rng.multinomial(len(t),np.full(len(t),1./len(t)),size=NBOOT)
        z=np.stack([score[key] for key in CORNERS])
        k=z[...,3]
        n=z[...,2]
        mass.extend(summarize(tag,"K,V",k,n,t))
        for a,b in [(4,t.shape[1]+3)]+(INTERVALS if tag=="books" else []):
            label=tag if a==4 and b==t.shape[1]+3 else f"{tag}-{a}-{b}"
            choose=slice(a-4,b-3)
            subset=(result[0][:,choose],result[1]) if result is not None else None
            kk=k[...,choose]
            nn=n[...,choose]
            tt=t[:,choose]
            row=describe(label,"K,V",kk.reshape(4,-1),nn.reshape(4,-1),tt.ravel())
            out.append(row)
            rates=summarize_slice(label,subset,kk,nn,tt,draw)
            limits.extend(rates)
            assert abs(rates[0]["rate"]-row["log2"])<1.e-12
            assert abs(rates[len(rates)//2]["rate"]-row["log2_at_0.001"])<1.e-12
    for name,rows in [("logit",out),("bounds",limits),("mass",mass),("entropy",recovered)]:
        if not rows:
            continue
        dest=HOME/f"confirm-channel-{name}.csv"
        with dest.open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print("primary",limits[0])


def synthetic():
    def lp(z):
        return z-np.logaddexp.reduce(z,axis=-1,keepdims=True)
    rng=np.random.default_rng(746617)
    count=0
    worst=0.
    logit_err=0.
    cert=0
    for v in (2,3,7,128,1000):
        logp=lp(rng.normal(size=(90,v)))
        p=np.exp(logp)
        t=-logp[:,0]
        E=-(p*logp).sum(-1)
        assert np.min(-np.expm1(-t))>=.01
        for additive in [False,True]:
            z=2*rng.normal(size=(4,90,v))
            scale=np.exp(.9*rng.normal(size=(4,90)))
            if additive:
                z[3]=z[1]+z[2]-z[0]
                z/=scale[...,None]
            def delta(x):
                value=lp(x)
                return (p*(logp-value)).sum(-1)+value[...,0]
            d=delta(z)
            for c in (.21,.93,1.08,1.82):
                dc=delta(c*z[0])
                h,r=estimate(d[0],dc,c)
                error=abs(h-E)
                assert error.max()<1.e-10
                worst=max(worst,error.max())
                b,bp,ratio=stats(d,t,h,r,0.)
                v0=z[:,:,0]-(np.exp(lp(logp[:,1:]))*z[:,:,1:]).sum(-1)
                logit_err=max(logit_err,abs(v0-(d+h)/(-np.expm1(-t))).max())
                assert np.max(abs(abs(mixed(v0))-b))<1.e-8
                u=v0*np.array([1.,-1.,-1.,1.])[:,None]
                assert np.max(abs(bp-np.maximum(np.minimum(abs(u.min(0)),abs(u.max(0))),0.)*
                    (np.sign(u.min(0))==np.sign(u.max(0))))) <1.e-8
                assert ((bp>GUARD)==np.isposinf(ratio)).all()
                if additive:
                    assert (ratio<=scale.max(0)/scale.min(0)+GUARD).all() and (bp<GUARD).all()
                else:
                    cert+=int((bp>GUARD).sum())
                use=np.isfinite(ratio)
                # The limiting scales actually solve the signed sum constraint.
                good=u[:,use]*np.sign(mixed(d)[use])
                weights=np.where(good<0,ratio[use],1.)
                assert np.abs((good*weights).sum(0)).max()<1.e-7
                # Every error within the stated tolerance gives a valid lower bound.
                perturb=lambda x:x+rng.uniform(-2*EPS,2*EPS,x.shape)
                d1=perturb(d)
                h1,r1=estimate(d1[0],perturb(dc),c)
                assert (abs(h1-E)<=r1*EPS+1.e-10).all()
                t1=t+rng.uniform(-EPS,EPS,t.shape)
                b1,bp1,rho=stats(d1,t1,h1,r1,EPS)
                assert (b1<=b+GUARD).all() and (bp1<=bp+GUARD).all() and (rho<=ratio+GUARD).all()
                count+=len(t)
    assert cert>=1 and logit_err<1.e-8
    print("synthetic 2x2",count,"strict",cert,"max entropy error",worst,"max projection error",logit_err)


if __name__=="__main__":
    synthetic()
    if sys.argv[1:]!=["--self-test"]:
        run(Path(sys.argv[1]))
