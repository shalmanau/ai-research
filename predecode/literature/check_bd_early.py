"""Frozen early forecasts of first-token event horizons from the native BD outputs."""
import csv
import hashlib
import os
from pathlib import Path
import sys
import tempfile
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
DATA=HERE.parent/"reports/native/knob-depth/turns.npz"
BASE=.49609375
LEVELS=(-64.,-56.,-48.,-40.,-36.,-32.,-28.,-24.,-20.,-16.,-12.,-10.,-8.,-6.,-4.,-2.,0.,BASE,
        2.,4.,6.,8.,10.,12.,16.,20.,24.,28.,32.,40.,48.,56.,64.)
METHODS=("coordinate","gate_only","radius_only","last","constant","geometry")
SEED=155963
COUNT=20000


def write(path,rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def forecast(g,r,c,event):
    """No later states are accepted, including the radius after step six."""
    assert g.shape[1]==6 and r.shape[1]==6 and c.shape[1]==2
    assert g.shape==r.shape and c.shape[0]==g.shape[0] and c.shape[2]==g.shape[2]
    first=7 if event=="gate" else 6
    h=np.arange(first,19)
    z=(h-6+int(event!="gate"))[None,None,:]
    active=(g[:,2:6,:]>0).all(1)
    if event=="angle45":active&=(c>np.float32(np.sqrt(.5))).all(1)
    q=g*r
    raw={
        "coordinate":(q[:,3],q[:,5],2),
        "gate_only":(g[:,3],g[:,5],2),
        "radius_only":(r[:,3],r[:,5],2),
        "last":(q[:,4],q[:,5],1),
    }
    predicted={name:(v[...,None]+z*((v-u)/n)[...,None]<=0) for name,(u,v,n) in raw.items()}
    predicted["constant"]=np.broadcast_to(z>=4,predicted["coordinate"].shape)
    if event=="angle45":
        dp=r[:,5]**2-r[:,4]*r[:,5]*c[:,1]
        sq=r[:,4]**2+r[:,5]**2-2*r[:,4]*r[:,5]*c[:,1]
        date=np.where((sq>0)&(dp<0),5-dp/np.maximum(sq,1.e-30),np.inf)
        predicted["geometry"]=date[...,None]<=h
    return h,active,predicted


def checked_data():
    print("first-token archive SHA",hashlib.sha256(DATA.read_bytes()).hexdigest())
    with np.load(DATA,allow_pickle=False) as archive:
        assert archive["levels"].tolist()==list(LEVELS)
        assert len(np.unique(archive["source"]))==256
        arrays={key:archive[key].astype("d") for key in ("g","norm","cos","gate","angle45")}
    r,g,c=[arrays[k] for k in ("norm","g","cos")]
    assert r.shape==(33,19,256) and g.shape==(33,18,256) and c.shape==(33,15,256)
    assert all(np.isfinite(u).all() for u in arrays.values())
    def first(x):return np.where(x.any(1),4+x.argmax(1),-1)
    gate=np.where(g[:,2]>0,first(g[:,3:]<=0),-2)
    angle=first(c<=np.float32(np.sqrt(.5)))
    np.testing.assert_array_equal(gate,arrays["gate"])
    np.testing.assert_array_equal(angle,arrays["angle45"])
    return arrays


def metric(rows,active):
    n=active.sum(-1)
    return (rows*active).sum(-1)/np.maximum(n,1)


def bootstrap(groups,loss,active,draws,reps):
    """Paired complete-ID bootstrap, equal weights per included setting."""
    keys=list(loss)
    valid=active[groups]
    retained=valid.sum(-1)
    assert (retained>0).all()
    scored=np.stack([loss[name][groups]*valid for name in keys],axis=-1).astype("d")
    # count / (bootstrap count at each setting); do not pool settings with more retained IDs.
    W,I,K=scored.shape
    combined=np.concatenate([valid[...,None],scored],axis=-1).transpose(1,0,2).reshape(I,-1)
    hist=np.empty((reps,K),dtype="d")
    for start in range(0,reps,1024):
        z=(draws[start:start+1024]@combined).reshape(-1,W,K+1)
        assert (z[:,:,0]>0).all()
        hist[start:start+len(z)]=(z[:,:,1:]/z[:,:,:1]).mean(1)
    return hist


def report(arrays,path,reps=COUNT):
    rng=np.random.default_rng(SEED)
    values=np.asarray(LEVELS)
    g,r,c=[arrays[k] for k in ("g","norm","cos")]
    m=g.shape[-1]
    draws=rng.multinomial(m,[1./m]*m,size=reps).astype("d")
    aggregate=[];individual=[];horizon=[]
    for event in ("gate","angle45"):
        observed=arrays[event]
        h,active,forecasted=forecast(g[:,:6],r[:,:6],c[:,:2],event)
        assert not (((observed>0)&(observed<h.min())|(observed==-2))&active).any()
        true=(observed[...,None]>0)&(observed[...,None]<=h)
        loss={key:(y!=true).sum(-1) for key,y in forecasted.items()}
        for name,y in forecasted.items():
            n=active.sum(-1)
            # Only eligible rows have three known-positive gate values and a future first event.
            assert np.all(np.diff(y[active].astype("i"),axis=-1)>=0)
            for i,weight in enumerate(values):
                keep=active[i]
                per=loss[name][i,keep]
                individual.append(dict(event=event,weight=weight,method=name,n=int(n[i]),
                            right=int(((observed[i]<0)&keep).sum()),pred_right=int(((~y[i,:,-1])&keep).sum()),
                            loss=per.mean() if len(per) else None,
                            exact_status=(per==0).mean() if len(per) else None,
                            within_one=(per<=1).mean() if len(per) else None))
            for j,step in enumerate(h):
                correct=(true[...,j]==y[...,j])&active
                for i,weight in enumerate(values):
                    horizon.append(dict(event=event,weight=weight,method=name,horizon=int(step),
                                n=int(n[i]),fraction=correct[i].sum()/n[i] if n[i] else None))
        selected={"positive":(values>=2)&(values<=24),"center":abs(values)<=24,
                  "negative":(values<=-2)&(values>=-24)}
        for family,mask in selected.items():
            hist=bootstrap(mask,loss,active,draws,reps)
            for j,key in enumerate(loss):
                d=loss[key]
                estimate=metric(d,active)[mask].mean()
                gain=metric(d-loss["coordinate"],active)[mask].mean()
                primary=event=="gate" and family=="positive" and key in ("gate_only","radius_only")
                q=.0125 if primary else .025
                low,high=np.quantile(hist[:,j]-hist[:,0],[q,1-q])
                near=metric(d<=1,active)[mask].mean()
                strict=metric(d==0,active)[mask].mean()
                cen=metric(observed==-1,active)[mask].mean()
                row=dict(event=event,family=family,method=key,loss=estimate,vs_coordinate=gain,
                         lo=low,hi=high,coverage=1.-2*q,within_one=near,exact_status=strict,
                         unseen=cen,n=int(active[mask].sum()),weight_count=int(mask.sum()))
                aggregate.append(row)
                print(event,family,key,"loss/gain/lo/hi/within1",*[round(float(a),4) for a in
                                              (estimate,gain,low,high,near)])
    write(path/"bd-early-means.csv",aggregate)
    write(path/"bd-early-settings.csv",individual)
    write(path/"bd-early-horizons.csv",horizon)
    focus={r["method"]:r for r in aggregate if r["event"]=="gate" and r["family"]=="positive"}
    passed=focus["coordinate"]["loss"]<1 and min(focus[k]["lo"] for k in ("gate_only","radius_only"))>0
    print("prespecified test",passed)
    return aggregate


def selftest():
    rng=np.random.default_rng(108614)
    W,I=len(LEVELS),96
    event=rng.integers(7,23,(W,I))
    r=rng.uniform(.25,1.3,(W,19,I))
    q=np.stack([event-step for step in range(1,19)],axis=1)
    g=q/r[:,:18]
    # Remove tiny arithmetic cancellation at exact crossings.
    g=(q-.2)/r[:,:18]
    c=np.ones((W,15,I))
    for j in range(4,19):c[:,j-4]=np.where(j>=event-1,.5,1.)
    data=dict(g=g,norm=r,cos=c,gate=np.where(event<=18,event,-1),
              angle45=np.where(event-1<=18,event-1,-1))
    with tempfile.TemporaryDirectory() as temp:
        reports=report(data,Path(temp),300)
        assert all(r["loss"]==0 for r in reports if r["method"] in ("coordinate","last"))
        assert all(r["loss"]>0 for r in reports if r["method"] in ("radius_only","gate_only"))
    print("synthetic event forecast and censoring tests passed")


if __name__=="__main__":
    if "--test" in sys.argv:selftest()
    else:report(checked_data(),HERE)
