"""Offline cross-checks, no training or network required."""
from experiment import PAIRS
from analysis import summarize,check_saved
from data import load, ROOT
import numpy as np
import pandas as pd

def verify():
    d=pd.read_csv(ROOT/'results.csv')
    s=pd.read_csv(ROOT/'summary.csv').set_index(['dataset','method'])
    w=pd.read_csv(ROOT/'width.csv')
    assert len(d)==2250 and len(w)==1350
    assert not d.duplicated(['dataset','pair','method']).any()
    assert not w.duplicated(['dataset','pair','method','alpha']).any()
    assert d['seed'].nunique()==90 and w['seed'].nunique()==90
    np.testing.assert_allclose(d.new,(d['first']+d['second'])/2)
    np.testing.assert_allclose(d.all_classes,.2*d.new+.8*d.old)
    assert (d.old<=d.old_base+1e-8).all() and (w.old<=w.old_base+1e-8).all()
    assert (d.new+d.wrong_names<=1+1e-8).all()
    assert d.groupby(['dataset','pair']).shared.nunique().eq(1).all()
    assert all(not set(p[1:])&set(g[1:]) for p,g in zip(d.pair,d.shared))
    assert set(d.pair)==set(w.pair)=={'p'+str(x)+str(y) for x,y in PAIRS}
    for metric in ['new','old','binary','false_new','wrong_names']:
        np.testing.assert_allclose(d.groupby(['dataset','method'])[metric].mean()*100,s[metric])
    for ds in ['mnist','fashion']:
        (_,y),(test,truth)=load(ds)
        assert np.bincount(y).min()>=3200
        pred=check_saved(ds,test)
        rate=np.mean([(pred[truth==k]==k).mean() for k in [0,1]])
        row=d[(d.dataset==ds)&(d.method=='hybrid')&(d.pair=='p01')].iloc[0]
        np.testing.assert_allclose(rate,row.new)
        p=d[d.dataset==ds].pivot(index='pair',columns='method',values='new')
        assert (p.aligned>p.direct).sum()==45
    print('OK · 90 main and 90 follow-up tasks, 20 000 saved-model predictions')
if __name__=='__main__':
    verify()
