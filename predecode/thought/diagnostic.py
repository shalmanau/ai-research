"""Budget control and task-by-fold checks on v3 development rows. No held-out test data."""
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from thought import score as S
import argparse

def conditioned_auc(change,ranks,domains,folds):
    num=0.;den=0
    for ds in np.unique(domains):
        for f in np.unique(folds):
            m=(domains==ds)&(folds==f)&(change!=0)
            n1=int((change[m]>0).sum())
            pairs=n1*(m.sum()-n1)
            if pairs:
                num+=S.auc(change[m],ranks[m])*pairs
                den+=pairs
    return (num/den if den else np.nan),int(den)

def envelope(x,y,budget):
    # Upper envelope of all mixtures of at most two methods.
    # This is an ex-post DEV comparator, never a deployment rule.
    best=(-np.inf,None,None,None)
    feasible=np.flatnonzero(x<=budget+1e-10)
    for i in feasible:
        if y[i]>best[0]:best=(float(y[i]),int(i),int(i),0.)
        for j in np.flatnonzero(x>budget+1.e-10):
            a=max(0.,min(1.,(budget-x[i])/(x[j]-x[i])))
            z=(1.-a)*y[i]+a*y[j]
            if z>best[0]:best=(float(z),int(i),int(j),float(a))
    return best

def explore(rows,dest):
    assert set(r['split'] for r in rows)=={'train'}
    assert len({r['sha'] for r in rows})==len(rows)
    policy=S.report(rows,dest)
    ds=np.array([r['domain'] for r in rows])
    assert len(set(np.unique(ds,return_counts=True)[1]))==1
    folds=np.array([int(r['sha'][:8],16)%4 for r in rows])
    h48=policy['48']['hit'];h192=policy['192']['hit'];change=h192-h48
    names=[k for k in policy if k not in ('shift','oracle','key','value','unsigned','other')]
    bench=[];front=[];pairs=[]
    for group in [*np.unique(ds),'all']:
        m=(ds==group) if group!='all' else np.ones(len(rows),bool)
        x=np.array([policy[k]['price'][m].mean() for k in names])
        y=np.array([policy[k]['hit'][m].mean() for k in names])
        for method,one in policy.items():
            n=int(m.sum());acc=one['hit'][m].mean()
            cost=one['price'][m].mean()
            upper,i,j,mix=envelope(x,y,cost)
            if i is not None:
                front.append(dict(group=group,method=method,correct_percent=100*acc,average_tflop=cost,
                       cheap=names[i],expensive=names[j],expensive_rate=mix,
                       comparator_percent=100*upper,advantage_pp=100*(acc-upper)))
            if one['score'] is None:continue
            s=one['score']
            ok=m&(change!=0)
            within,total=conditioned_auc(change[m],s[m],ds[m],folds[m])
            pooled=S.auc(change[ok],s[ok])
            bench.append(dict(group=group,method=method,n=n,repairs=int((change[m]>0).sum()),
                            damage=int((change[m]<0).sum()),pairs=total,pooled=pooled,within=within))
            if group=='all' and method in ('native','project','mirror','shift','challenge','uncertain'):
                print('checks',method,'pairs',total,'AUC',round(pooled,3),round(within,3),'vs envelope (pp)',round(100*(acc-upper),2))
        for name in names:
            gap=(policy['shift']['hit']-policy[name]['hit'])[m]
            plus=int((gap>0).sum());minus=int((gap<0).sum())
            # Descriptive only: fitted policies share training folds.
            pairs.append(dict(group=group,vs=name,plus=plus,minus=minus,n=len(gap),gain_pp=100*gap.mean(),
              price_ratio=policy['shift']['price'][m].sum()/policy[name]['price'][m].sum(),
              descriptive_discordance_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.))
    for end,results in [('front',front),('pairs',pairs),('conditional',bench)]:S.table(str(dest)+'-'+end+'.csv',results)
    return bench,front,pairs

def selftest():
    from thought.test_score import examples
    import tempfile
    a=np.array([1.,2.,3.,5.]);b=np.array([.5,.4,.7,.5])
    assert abs(envelope(a,b,2.)[0]-.60)<1.e-10
    assert envelope(a,b,3.)[:2]==(.70,2)
    assert envelope(a,b,.99)[1] is None
    d=np.array([1,-1,1,-1]);x=np.array([.2,.2,.9,.9]);f=np.array([0,0,1,1])
    assert conditioned_auc(d,x,f,2*f)==(.5,2)
    rows=[dict(r,split='train') for r in examples()]
    with tempfile.TemporaryDirectory() as td:
        z,front,pairs=explore(rows,Path(td)/'positive')
        assert next(a['within'] for a in z if a['method']=='shift' and a['group']=='all')>.99
    print('conditional AUC + matched-cost mixture tests OK')

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('paths',nargs='*')
    a.add_argument('--dest',default='results/bt-pilot')
    cfg=a.parse_args()
    if not cfg.paths:selftest()
    else:explore(S.read(cfg.paths),cfg.dest)
