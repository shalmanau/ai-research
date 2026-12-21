"""Analyze the hidden-state crossings using the archived logit margins."""
from pathlib import Path
import pandas as pd
import numpy as np
from itertools import permutations
ROOT=Path(__file__).resolve().parent
ARM=['clean','mask','no_mask','subject','other','same_mask','whole','no_subject','no_other']
def read():
    margins=pd.read_csv(ROOT/'margins.csv')
    cases=pd.read_csv(ROOT/'sentences.csv')
    df=margins.merge(cases,on='id',validate='many_to_one')
    assert df.shape[0]==13*len(cases)==4992
    assert not df.duplicated(['id','step']).any()
    assert (df[ARM].abs().min().min()>0) and df[ARM].notna().all().all()
    return df

def score(d):
    return d[ARM].gt(0).eq(d.label,axis=0)

def contributions(data):
    # For singular -> plural swaps the three sets are subject (1), mask (2) and all remaining positions (4).
    v=data[data.label==0].copy()
    f=v[['clean','subject','mask','no_other','other','no_mask','no_subject','whole']].values
    result=np.zeros((len(f),3))
    for perm in permutations(range(3)):
        flags=0
        for i in perm:
            new=flags|(1<<i)
            result[:,i]+=(f[:,new]-f[:,flags])/6
            flags=new
    np.testing.assert_allclose(result.sum(1),v.whole-v.clean,atol=1e-7)
    v[['subject_phi','mask_phi','other_phi']]=result
    v['gap']=v.whole-v.clean
    return v[['id','case','step','noun','subject_phi','mask_phi','other_phi','gap']]

def summarize(data):
    scorecard=score(data)
    valid=scorecard.clean & ~scorecard.whole
    tabs=[]
    for group,idx in [('all',data.index),('both',data.index[valid])]+list(data.groupby('case').groups.items()):
        entries=scorecard.loc[idx].groupby(data.step)
        sub=entries.mean()*100
        sub['n']=entries.size()
        tabs.append(sub.assign(group=group).reset_index())
    acc=pd.concat(tabs,ignore_index=True)
    phi=contributions(data)
    phi.to_csv(ROOT/'effects.csv',index=False)
    acc.to_csv(ROOT/'summary.csv',index=False)
    return acc,phi

def paired(d):
    # Resample whole subject families, NOT independent sentences.
    rng=np.random.default_rng(2160)
    boot=rng.integers(32,size=(10000,32))
    sc=score(d).astype(float)
    cols=['mask','subject','other','same_mask','no_mask','clean']
    v=sc[cols].groupby([d.noun,d.step]).mean().unstack()
    assert len(v)==32
    rows=[]
    for name in cols:
        for a,b in [(4,8),(3,9),(1,11)]:
            delta=100*(v[name][a]-v[name][b]).to_numpy()
            low,high=np.percentile(delta[boot].mean(1),[2.5,97.5])
            rows.append(dict(arm=name,early=a,late=b,delta=delta.mean(),low=low,high=high))
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'contrasts.csv',index=False)
    return frame
if __name__=='__main__':
    d=read()
    a,v=summarize(d)
    print(a[a.group=='all'].round(2).to_string(index=False))
    print(v.groupby('step')[['subject_phi','mask_phi','other_phi','gap']].mean().round(2))
    print(paired(d).round(2))
