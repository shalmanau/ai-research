"""Fixed interpolation and pre-registered readout association for knob-depth."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from check_bd_two import DATA,HERE,BASE,LEVELS,POS,TEST,anchor,median,write

STEPS=np.arange(6,15)
MAIN=("news","tiny","squad")


def forecasts(weights):
    w=np.asarray(weights,dtype="d")
    # Any predictions comparing to actual trajectories use "gate" only as diagnostics.
    with np.load(DATA,allow_pickle=False) as archive:
        assert archive["levels"].tolist()==list(LEVELS)
        g,r=[archive[k].astype("d")[POS][:,[3,5],:4] for k in ("g","norm")]
        observed=median(archive["gate"])
    A4,A6=np.median(g*r,axis=-1).T
    def times(v,constant=False):
        a,b=anchor(A4,v),anchor(A6,v)
        slope=.5*(a-b) if not constant else .5*(A4-A6).mean()
        assert (a>0).all()
        return np.where(slope>0,4+a/np.maximum(slope,1.e-12),np.inf)
    native=times(np.array([BASE]))[0]
    offset=times(w)-native
    x=10+offset
    shared=10+times(w,True)-times(np.array([BASE]),True)[0]
    dates=10+anchor(observed[POS],w)-anchor(observed[POS],BASE)
    truth={v:(int(o) if o>0 else 14) for v,o in zip(LEVELS,observed)}
    actual=np.array([truth.get(v,np.nan) for v in w])
    predictions={"two-four":x,"constant":np.full(len(w),10.),"common":shared,"dates":dates,"observed":actual}
    return native,predictions


def round_step(x):
    return np.minimum(14,np.maximum(6,np.floor(x+.5)))


def row_predictions(w):
    native,p=forecasts(w)
    pred=[]
    for i,theta in enumerate(w):
        pred.append(dict(weight=theta,raw=p["two-four"][i],tau0=native,
                  **{k:round_step(v[i]) if np.isfinite(v[i]) or np.isinf(v[i]) else "" for k,v in p.items()}))
    return pred


def source(folder,tag):
    name=folder/(tag+".npz")
    print("read",name.name,hashlib.sha256(name.read_bytes()).hexdigest())
    with np.load(name,allow_pickle=False) as doc:
        w=doc["values"].astype("d")
        assert np.array_equal(doc["steps"],STEPS)
        z=doc["stats"]
    docs={"news":24,"tiny":24,"squad":24,"test":4,"calibration":1}
    assert z.shape==(len(w),9,docs[tag],59 if tag=="calibration" else 123,4),z.shape
    assert np.isfinite(z).all() and len(np.unique(w))==len(w)
    assert np.max(abs(z[np.where(w==BASE)[0][0],4,:,:,3]))<2.e-5
    ok=np.abs(w)<=24
    return w[ok],z[ok].mean((2,3),dtype="d")


def compare(data):
    common=sorted(set.intersection(*(set(data[tag][0].tolist()) for tag in MAIN)))
    assert BASE in common
    changed=[x for x in common if x!=BASE]
    assert len(changed)>=4 and min(changed)<0<max(changed)
    print("common",common)
    detail=[];agg=[];inv=[]
    for tag,(w,z) in data.items():
        subset=common if tag in MAIN else sorted(w.tolist())
        reorder=[w.tolist().index(x) for x in subset]
        w,z=w[reorder],z[reorder]
        _,pred=forecasts(w)
        kl=z[:,:,3];nll=z[:,:,2]
        best=STEPS[np.argmin(kl,axis=1)]
        base=w.tolist().index(BASE)
        assert np.isclose(best[base],10)
        keep=w!=BASE
        for key,vals in pred.items():
            raw=round_step(vals)
            v=keep&np.isfinite(raw)
            err=np.abs(raw-best)
            for i,val in enumerate(w):
                if not v[i]:continue
                detail.append(dict(dataset=tag,weight=val,method=key,step=raw[i],best=best[i],
                                error=err[i],kl_pred=kl[i,int(raw[i])-6],kl_best=kl[i,best[i]-6]))
            agg.append(dict(dataset=tag,method=key,n=int(v.sum()),mae=err[v].mean(),
                     exact=(err[v]==0).mean(),near=(err[v]<=1).mean()))
            print(tag,key,"mae/exact/near",*[round(float(x),4) for x in (err[v].mean(),(err[v]==0).mean(),(err[v]<=1).mean())])
            if key!="two-four":continue
            for j,k in enumerate(STEPS):
                pick=min(range(len(w)),key=lambda i:(abs(vals[i]-k),abs(w[i]-BASE),w[i]))
                bestidx=np.argmin(kl[:,j])
                inv.append(dict(dataset=tag,k=k,weight=w[pick],best_weight=w[bestidx],base_kl=kl[base,j],kl=kl[pick,j],
                       best_kl=kl[bestidx,j],base_nll=nll[base,j],nll=nll[pick,j],best_nll=nll[bestidx,j],
                       accuracy=z[pick,j,1],base_accuracy=z[base,j,1]))
    write(HERE/"bd-inverse-setting.csv",detail)
    write(HERE/"bd-inverse-means.csv",agg)
    write(HERE/"bd-inverse-choice.csv",inv)
    primary=[r for r in agg if r["dataset"] in MAIN and r["method"]=="two-four"]
    assert len(primary)==3
    q=np.mean([r["mae"] for r in primary])
    print("primary",q,"pass",bool(q<=1))


def main():
    w=sorted(set(LEVELS)|set(TEST))
    w=np.asarray([v for v in w if abs(v)<=24])
    rows=row_predictions(w)
    assert rows[w.tolist().index(BASE)]["two-four"]==10
    write(HERE/"bd-inverse-predictions.csv",rows)
    print("forecast SHA",hashlib.sha256((HERE/"bd-inverse-predictions.csv").read_bytes()).hexdigest())
    print("depth order",[(r["weight"],int(r["two-four"])) for r in rows])
    if len(sys.argv)>1:
        folder=Path(sys.argv[1])
        data={tag:source(folder,tag) for tag in (*MAIN,"test","calibration")}
        compare(data)


if __name__=="__main__":main()
