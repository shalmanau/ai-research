"""Reconcile counts and compare saved traces, without training or network access."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
from analysis import ROOT,read

def net_table(d,save=False):
    a=d.query("model=='shared' and cut=='half' and step==6").copy()
    a['before_pct']=100*(a.both-a.broken)/a.both
    a['change_pp']=100*(a.back-a.newly_lost)/a.both
    a['after_pct']=a.before_pct+a.change_pp
    g=np.random.default_rng(8149)
    samples=g.integers(10,size=(20000,10))
    table=a.groupby('route')[['both','broken','back','newly_lost','before_pct','after_pct','change_pp']].mean()
    for r in table.index:
        v=a[a.route==r].sort_values('seed').change_pp.to_numpy()
        table.loc[r,['low','high']]=np.percentile(v[samples].mean(1),[2.5,97.5])
        table.loc[r,'positive']=(v>0).sum()
    if save:
        table.to_csv(ROOT/'balance.csv')
    return table

def validate(tables):
    d,c,x,e=tables
    assert len(d)==3600 and not d.duplicated(['model','seed','route','cut','step']).any()
    assert len(c)==540 and not c.duplicated(['model','seed','cut','route']).any()
    assert len(e)==270 and not e.duplicated(['model','seed','route']).any()
    assert (d.n==10000).all() and (d.correct+d.donor_answer<=d.n).all()
    assert (d.both>=d.broken+d.newly_lost).all()
    assert (d.broken>=d.back+d.switched).all()
    assert (d.query("step==3")[['newly_lost','back']]==0).all().all()
    assert (d.query("cut in ['same','clean']").broken==0).all()
    f=d.query("cut=='full'")
    assert (f.both==f.broken).all()
    assert ((d.query("step==3").groupby(['seed','model','cut'])[['correct','donor_answer','broken']].nunique())==1).all().all()
    assert c.groupby(['seed','cut']).broken.nunique().eq(1).all()
    assert (c.back<=c.broken).all()
    assert e.groupby('seed').n.nunique().eq(1).all()
    assert (e.n>=e.wrong).all() and (e.wrong>=e.chosen).all()
    assert (e.query("route=='original'").wrong==0).all()
    for source,donor in [('off','off'),('donor','original')]:
        assert np.array_equal(f[f.route==source].donor_answer,d[(d.cut=='clean')&(d.route==donor)].correct)
    z=json.loads((ROOT/'demo.json').read_text())
    with np.load(ROOT.parents[1]/'12_transplant'/'mnist_14.npz') as npz:
        y=npz['test_label']
    assert [a['index'] for a in z]==list(range(30))
    for a in z:
        assert a['true']==y[a['index']] and a['donor']==y[a['donor_index']] and a['true']!=a['donor']
        for route in ['off','original','donor_view','half','noise']:
            assert len(a[route])==7 and a[route][:3]==a['clean'][:3]
        for cut in ['half','full']:
            for route in ['off','original','donor'] if cut=='full' else ['original']:
                row=x[(x['index']==a['index'])&(x.cut==cut)&(x.route==route)]
                if len(row):
                    k='half' if cut=='half' else ('donor_view' if route=='donor' else route)
                    assert row.iloc[0][['answer3','answer4','answer5','answer6']].tolist()==a[k][3:]
    return '30 моделей, 3 600 строк основной серии, 270 строк дополнительной серии, 30 примеров проверены.'
if __name__=='__main__':
    tables=read()
    print(validate(tables))
    print(net_table(tables[0],True).round(2).to_string())
