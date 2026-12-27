"""Descriptive threshold and partial-observation sensitivity over the finite cohort."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from reader import COUNTRIES,EVENTS,Store,ROOT
from report import outcome,write_csv


def risk_scan(data,meta):
    np.testing.assert_allclose(data,data.round(),rtol=0.,atol=1.e-7)
    values=np.asarray(data.round(),int)
    index=meta[:,3]
    months=(np.datetime64("2018-01-01")+index.astype("timedelta64[D]")).astype("datetime64[M]").astype(int)%12+1

    def rates(cut,use):
        def ambiguous(i):return (values[:,i]<cut)&(values[:,i+1]>=cut)
        a,b,c=map(ambiguous,[1,3,5])
        n=int(np.sum(use&a))
        nb=int(np.sum(use&a&~b))
        nc=int(np.sum(use&a&~c))
        assert np.all(~c|b)
        return dict(n=int(use.sum()),A_ambiguous=n,B_invariant_on_A=nb,C_invariant_on_A=nc,
                    B_lost_A_decisions=int(np.sum(use&~a&b)),B_over_C=nb/nc if nc else None,
                    B_resolve=nb/n if n else None,B_high=int(np.sum(use&a&~b&(values[:,0]>=cut))))
    all_rows=np.ones(len(data),dtype=bool)
    threshold=[dict(first_high_count=cut,**rates(cut,all_rows)) for cut in range(1,52)]
    year=[dict(excluded_month=m,**rates(11,months!=m)) for m in range(1,13)]
    write_csv("risk_scan.csv",threshold)
    write_csv("leave_month.csv",year)
    for name,rows in [("risk cutoffs",threshold),("month left out",year)]:
        for key in ["B_over_C","B_resolve","B_lost_A_decisions"]:
            key0=next(iter(rows[0]))
            vals=[(row[key],row[key0]) for row in rows if row[key]!=None]
            print(name,key,"range",min(vals),max(vals))


def obs_data(meta):
    rows=[]
    cloud=[]
    for cid,country in enumerate(COUNTRIES):
        store=Store(ROOT,country,False)
        ids=meta[meta[:,0]==cid,2]
        order=list(dict.fromkeys(ids.tolist()))
        assert set(order)==set(store.station_ids)
        cc=[]
        for sid in order:
            t=store.values("t2m",sid)
            c=store.values("tcc",sid)
            cc.append(c)
            for ev,test,strict,x in [(0,t<273.15,t<273.15,t),(1,t>291.15,t>291.15,t),
                                     (2,c>=.875,c>.875,c)]:
                n=len(x)
                missing=np.isnan(x)
                rows.append(np.column_stack([np.full(n,cid),np.full(n,ev),np.full(n,sid),np.arange(n),
                                             missing.any(axis=1),outcome(test),outcome(test|missing),
                                             outcome(strict),outcome(strict|missing)]))
        c=np.vstack(cc)
        vals=c[~np.isnan(c)]
        cloud.append(dict(country=country,all=int(c.size),valid=int(vals.size),
                          distinct=int(len(np.unique(vals))),exact_octas=int((np.round(vals*8)==vals*8).sum()),
                          exactly_seven=int((vals==.875).sum()),fully_covered=int((vals==1.).sum()),
                          minimum=float(vals.min()) if vals.size else None,maximum=float(vals.max()) if vals.size else None))
    write_csv("cloud_values.csv",cloud)
    x=np.vstack(rows)
    np.testing.assert_array_equal(x[:,:4],meta[:,:4])
    missing,lo,hi,strict0,strict1=x[:,4:].T
    assert np.all(lo<=hi)
    np.testing.assert_array_equal(np.where(missing,-1,lo),meta[:,4])
    return missing.astype(bool),lo,hi,strict0,strict1


def partial(data,meta):
    missing,lo,hi,strict0,strict1=obs_data(meta)
    a=(data[:,1]<10.2)&(data[:,2]>=10.2)
    b_low=(data[:,4]<10.2)
    b_high=(data[:,3]>=10.2)
    rows=[]
    selections=[("all","all",np.ones(len(data),dtype=bool))]
    selections += [("all",ev,meta[:,1]==i) for i,ev in enumerate(EVENTS)]
    selections += [(c,"all",meta[:,0]==j) for j,c in enumerate(COUNTRIES)]
    selections += [(c,"cloud",(meta[:,0]==j)&(meta[:,1]==2)) for j,c in enumerate(COUNTRIES)]
    for country,ev,mask in selections:
        for scope,pick in [("population",mask),("A_ambiguous",mask&a),
                           ("B_low_on_A",mask&a&b_low),("B_high_on_A",mask&a&b_high),
                           ("B_low",mask&b_low),("B_high",mask&b_high)]:
            if not pick.any():continue
            def avg(x):return float(x[pick].mean())
            row=dict(country=country,event=ev,scope=scope,n=int(pick.sum()),complete=int(np.sum(pick&~missing)),
                     complete_positive=int(lo[pick&~missing].sum()),known_positive=int(lo[pick].sum()),
                     known_negative=int((1-hi[pick]).sum()),unresolved=int(np.sum(pick&(lo!=hi))),
                     obs_lower=avg(lo),obs_upper=avg(hi),obs_strict_cloud_lower=avg(strict0),
                     obs_strict_cloud_upper=avg(strict1),ensemble=avg(data[:,0])/51,
                     B_lo=avg(data[:,3])/51,B_hi=avg(data[:,4])/51,
                     mean_gap_min=avg(lo-data[:,4]/51))
            rows.append(row)
            if country=="all" and scope=="B_low_on_A":
                print("partial observations",ev,json.dumps(row))
    write_csv("partial.csv",rows)
    return rows

if __name__=="__main__":
    with np.load("cache/check.npz",allow_pickle=False) as rec:
        data,meta=rec["endpoints"],rec["meta"]
    risk_scan(data,meta)
    partial(data,meta)
