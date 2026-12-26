"""Diagnostic controls conditional on the eligible IDs for BD early forecast."""
import numpy as np
from check_bd_early import checked_data,forecast,HERE,LEVELS,write


def crossscore(pred,truth):
    # All ordered pairs of distinct IDs, weighted equally.
    n=len(truth)
    assert n>=2 and pred.shape==truth.shape
    p=(pred.sum(0)-pred)/(n-1)
    result=np.where(truth,1-p,p).sum(1)
    # Independent explicit enumeration for 3 rows.
    for j in (0,n//2,n-1):
        assert np.isclose(result[j],(pred[np.arange(n)!=j]!=truth[j]).sum(1).mean())
    return result


def controls():
    arrays=checked_data()
    g,r,c=[arrays[k] for k in ("g","norm","cos")]
    settings=[];summary=[]
    for event in ("gate","angle45"):
        h,active,forecasts=forecast(g[:,:6],r[:,:6],c[:,:2],event)
        observed=arrays[event]
        truth=(observed[...,None]>0)&(observed[...,None]<=h)
        for i,v in enumerate(LEVELS):
            if not (2<=v<=24):continue
            keep=active[i]
            true=truth[i,keep]
            n=len(true)
            assert n>1 and np.all(observed[i,keep]!=-2)
            preds={key:pred[i,keep] for key,pred in forecasts.items()}
            preds["event-other"]=(true.sum(0)-true)*2 >= (n-1)
            raw=preds["coordinate"]
            preds["coordinate-other"]=(raw.sum(0)-raw)*2 >= (n-1)
            assert all(np.all(np.diff(u.astype("i"),axis=-1)>=0) for u in preds.values())
            losses={key:(u!=true).sum(1) for key,u in preds.items()}
            losses["all-swaps"]=crossscore(raw,true)
            seen=true[:,-1]
            for key,err in losses.items():
                right=~seen
                settings.append(dict(event=event,weight=v,method=key,n=n,seen=int(seen.sum()),unseen=int(right.sum()),
                    mean=err.mean(),seen_only=err[seen].mean() if seen.any() else None,
                    unseen_only=err[right].mean() if right.any() else None,
                    seen_contribution=err[seen].sum()/n,unseen_contribution=err[right].sum()/n))
        for large in (12,24):
            for key in losses:
                rows=[r for r in settings if r["event"]==event and r["method"]==key and r["weight"]<=large]
                total=sum(x["n"] for x in rows)
                seen=sum(x["seen"] for x in rows)
                assert len(rows)==(6 if large==12 else 9)
                def mean(k):return np.mean([r[k] for r in rows])
                avg=mean("mean")
                a,b=mean("seen_contribution"),mean("unseen_contribution")
                assert np.isclose(a+b,avg)
                summary.append(dict(event=event,max_weight=large,method=key,n=total,seen=seen,unseen=total-seen,
                                   mean=avg,seen_contribution=a,unseen_contribution=b))
                print(event,large,key,total,seen,"loss/seen-contribution/unseen-contribution",
                      *(round(float(v),5) for v in (avg,a,b)))
    write(HERE/"bd-control-means.csv",summary)
    write(HERE/"bd-control-settings.csv",settings)


if __name__=="__main__": controls()
