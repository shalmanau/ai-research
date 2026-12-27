"""Recompute all station counts, check interval containment and report subgroup rates."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np

from adjacent import signature
from reader import COUNTRIES,EVENTS,ROOT,series
from run_flow import bounds

RISK_CUTOFF=51*.2
TOL=1.e-7


def fraction(den,num):return float(num)/float(den) if den else None


def write_csv(name,items):
    with open(name,"w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=items[0])
        w.writeheader()
        w.writerows(items)


def classify(interval,eps=TOL):
    return np.where(interval[:,0]>=RISK_CUTOFF-eps,1,
                    np.where(interval[:,1]<RISK_CUTOFF-eps,-1,0))


def outcome(x):
    # Independent from both the maximal-run scan and the adjacent LP.
    hit=x[...,3:]&x[...,2:-1]&x[...,1:-2]&x[...,:-3]
    return np.any(hit,axis=-1)


def measurements():
    hashes={}
    sig=[]
    alt_sig=[]
    flow=[]
    alt_flow=[]
    alternate_at=[]
    metadata=[]
    begin=0
    data_notes=Counter()
    bit_temporal=Counter()
    for chunk in series(metadata=hashes):
        f=chunk["forecast"]
        country=chunk["country"]
        variable=chunk["event"]
        sig.append(signature(f))
        all5=bounds(f,4)
        counts=outcome(f).sum(axis=1)
        np.testing.assert_array_equal(all5[:,0],counts)
        flow.append(all5)
        is_alt=chunk["different"]
        if is_alt.any():
            alternative=chunk["alternate"].astype(np.uint8)
            alt_sig.append(signature(alternative))
            alt_flow.append(bounds(alternative,4))
            alternate_at.extend((begin+np.flatnonzero(is_alt)).tolist())
        obs=chunk["outcomes"]
        actual=outcome(obs)
        measured=chunk["observed"]
        # Adjacent issue dates overlap at 16 lead times. These matched
        # observations should have identical bits wherever both paths are complete.
        ok=(np.diff(chunk["day"])==1)&measured[1:]&measured[:-1]
        bit_temporal[variable+"_checked"]+=int(ok.sum())*16
        bit_temporal[variable+"_mismatch"]+=int(np.sum(obs[:-1][ok,4:]!=obs[1:][ok,:-4]))
        for day,y,valid in zip(chunk["day"],actual,measured,strict=True):
            metadata.append((COUNTRIES.index(country),EVENTS.index(variable),chunk["station"],int(day),int(y) if valid else -1))
        for key in ("omitted","cutoff_rows","cutoff_bits","cloud_above_one"):data_notes[key]+=chunk[key]
        begin+=len(f)
    table=np.vstack(sig)
    alt_table=np.vstack(alt_sig) if alt_sig else table[:0]
    digest=hashlib.sha256(table.tobytes()+alt_table.tobytes()).hexdigest()
    stats=np.asarray(metadata)
    d=np.vstack(flow)
    with np.load("cache/A.npz",allow_pickle=False) as rec:
        assert rec["digest"].item()==digest
        a=rec["a"]
        aa=rec["alternate"]
    data=np.column_stack([d[:,:1],a,d[:,1:]])
    altered=data.copy()
    if alternate_at:
        df=np.vstack(alt_flow)
        altered[alternate_at]=np.column_stack([df[:,:1],aa,df[:,1:]])
    audit=dict(signature_digest=digest,first_date="2018-01-01",last_date="2018-12-31",
               hashes=hashes,**data_notes,**bit_temporal)
    return data,altered,stats,audit


def summarize(data,metadata,suffix=""):
    a,b,c=(data[:,j:j+2] for j in (1,3,5))
    ensemble=data[:,0]
    for pair in (a,b,c):
        assert np.all(pair[:,0]>=-TOL) and np.all(pair[:,1]<=51+TOL)
        assert np.all(pair[:,0]<=ensemble+TOL) and np.all(pair[:,1]>=ensemble-TOL)
        np.testing.assert_array_equal(classify(pair),classify(pair,1.e-10))
    for pair in (a,b):
        assert np.all(pair[:,0]<=c[:,0]+TOL) and np.all(pair[:,1]>=c[:,1]-TOL)
    states=np.stack([classify(pair) for pair in (a,b,c)],axis=1)
    true=np.where(ensemble>=RISK_CUTOFF,1,-1)
    for col in states.T:
        assert ((col==0)|(col==true)).all()
    country,kind,station,day,observed=metadata.T
    valid=observed>=0
    def mavg(x,mask):return float(x[mask].mean()) if mask.any() else None
    def count(mask):return int(mask.sum())
    ambiguous=states[:,0]==0
    settled_b=states[:,1]!=0
    settled_c=states[:,2]!=0
    assert np.all(~settled_b | settled_c)
    assert np.all(ambiguous | settled_c)
    widths=(data[:,[2,4,6]]-data[:,[1,3,5]])/51.
    rows=[]
    status=[]
    groups=[("all","all",np.ones(len(data),dtype=bool))]
    groups.extend((k,"all",country==j) for j,k in enumerate(COUNTRIES))
    groups.extend(("all",k,kind==j) for j,k in enumerate(EVENTS))
    groups.extend((cc,key,(country==i)&(kind==j)) for i,cc in enumerate(COUNTRIES) for j,key in enumerate(EVENTS))
    for cc,key,mask in groups:
        a0=mask&ambiguous
        b1=a0&settled_b
        c1=a0&settled_c
        item=dict(country=cc,event=key,all=count(mask),A_ambiguous=count(a0),
                  B_invariant_on_A=count(b1),C_invariant_on_A=count(c1),B_over_C=fraction(count(c1),count(b1)),
                  A_width_on_A=mavg(widths[:,0],a0),B_width_on_A=mavg(widths[:,1],a0),C_width_on_A=mavg(widths[:,2],a0),
                  B_all_ambiguous=count(mask&~settled_b),C_all_ambiguous=count(mask&~settled_c),
                  B_lost_A_decisions=count(mask&~ambiguous&~settled_b),
                  B_extra_C_decisions=count(c1&~settled_b),B_lower_gap_on_A=count(a0&(b[:,0]<c[:,0])),
                  B_upper_gap_on_A=count(a0&(b[:,1]>c[:,1])),observed_n=count(mask&valid),
                  observed_frequency=mavg(observed,mask&valid),member_frequency=mavg(ensemble/51,mask&valid))
        rows.append(item)
        if cc=="all" or key=="all":
            print(cc,key,"N",item["all"],"A?",item["A_ambiguous"],"B!",item["B_invariant_on_A"],
                  "C!",item["C_invariant_on_A"],"B/C",item["B_over_C"],"widths",
                  *(item[s+"_width_on_A"] for s in "ABC"))
        for label,subset in (("all",mask),("A_ambiguous",a0),("B_low_on_A",b1&(true<0)),
                             ("B_high_on_A",b1&(true>0)),("C_only_on_A",c1&~settled_b),
                             ("C_ambiguous",mask&~settled_c)):
            use=subset&valid
            status.append(dict(country=cc,event=key,subset=label,n=count(subset),observed=count(use),
                               observed_events=count(use&(observed==1)),observed_frequency=mavg(observed,use),
                               ensemble_frequency=mavg(ensemble/51,use),brier=mavg((ensemble/51-observed)**2,use)))
    write_csv("intervals"+suffix+".csv",rows)
    write_csv("outcomes"+suffix+".csv",status)
    return rows[0],states


def main():
    start=time.process_time()
    data,alternate,meta,audit=measurements()
    main,states=summarize(data,meta)
    print("SENSITIVITY TO FLOAT32 THRESHOLDS")
    alt,other=summarize(alternate,meta,suffix="_float32")
    audit.update(raw_rows=int(len(data)),check_groups=3*len(data),
                 sensitivity_endpoint_changes=int((np.abs(alternate[:,1:]-data[:,1:])>TOL).any(axis=1).sum()),
                 sensitivity_decision_changes=[int(x) for x in (states!=other).sum(axis=0)],
                 sensitivity_ensemble_changes=int((alternate[:,0]!=data[:,0]).sum()),
                 reported=main,alternative=alt,process_s=time.process_time()-start,
                 rss_peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print("audit",json.dumps({k:v for k,v in audit.items() if k not in ("hashes","reported","alternative")}))
    Path("audit.json").write_text(json.dumps(audit,sort_keys=True,indent=2)+"\n")
    np.savez_compressed("cache/check.npz",endpoints=data,meta=meta)


if __name__=="__main__":main()
