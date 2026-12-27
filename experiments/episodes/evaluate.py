"""E1 pilot. Compare forecasts of excursion length, count, and first arrival."""
import argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import stdtr
from scipy.stats import rankdata
from experiments.innovation.dependence import LEVELS,lag1,target_adj,norta_adj,markov
from experiments.innovation.probe import SOURCES
from .runs import from_output,repair,independence,event_curves,observed_events
from .bounds import sharp_full,sharp_adjacent

QUANTS=(.5,.75,.9)
SEEDS=(73,101,913)

def prep(data,quantiles=QUANTS):
    x=data['x_eval'];y=data['y']
    u=np.quantile(x,quantiles,axis=1).T
    raw=from_output(data,u)
    n,h=y.shape
    truth=observed_events((y[:,None,:]>u[:,:,None]).reshape(-1,h))
    return raw,truth,u

def simulated(data,q,m,s):
    x=data['x_eval']; n,h=data['y'].shape
    grid=data['grid']
    ix=np.argmin(np.abs(LEVELS[:,None]-grid[None,:]),axis=1)
    np.testing.assert_allclose(grid[ix],LEVELS)
    levels=data['q'][...,ix].astype(float)
    diff=data['d'][...,ix].astype(float)
    ff={'ask_twice':markov(norta_adj(levels,target_adj(levels,diff))),
        'rank_ar1':markov(np.tile(lag1(x,rank=True)[:,None],(1,h-1)))}
    cdf=np.diagonal(q[:,0],axis1=1,axis2=2).reshape(n,-1,h)
    rng=np.random.default_rng(s)
    eps=rng.standard_normal(size=(n,m,h)); chi=rng.chisquare(8,size=(n,m,1))
    u=np.lib.stride_tricks.sliding_window_view(x,h,axis=1)
    ranks=(rankdata(u,axis=1)-.5)/u.shape[1]
    for name in list(ff)+['schaake']:
        if name=='schaake':p=ranks
        else:p=stdtr(8,(eps@ff[name].transpose(0,2,1))/np.sqrt(chi/8))
        yield name, np.stack([observed_events(p>c[:,None,:]).mean(1)
                              for c in cdf.transpose(1,0,2)],axis=1).reshape(-1,3,h)

def lossrow(pred,truth,tag,seed=0):
    sq=(pred-truth)**2
    z=pd.DataFrame(sq.mean(-1),columns=['duration','count','first'])
    for k in (1,2,4,8):
        if k<=pred.shape[-1]:z['k'+str(k)]=sq[:,0,k-1]
    z['method']=tag; z['seed']=seed
    z['case']=np.arange(len(truth)); z['threshold']=np.tile(QUANTS,len(truth)//len(QUANTS))
    return z

def risk_intervals(q,truth,pred,k=4,threshold=.2):
    # Simultaneously constrain the family of forecasts at one fixed threshold only.
    lo,hi=sharp_full(q,k).T
    l0,h0=sharp_adjacent(q,k).T
    p=pred[:,0,k-1]
    assert (lo>=l0-2.e-8).all() and (hi<=h0+2.e-8).all()
    assert (lo<=p+1.e-8).all() and (hi>=p-1.e-8).all()
    y=truth[:,0,k-1]
    s=pd.DataFrame(dict(threshold=np.tile(QUANTS,len(y)//len(QUANTS)),lo=lo,hi=hi,
                        lo2=l0,hi2=h0,p=p,actual=y.astype(int),width=hi-lo,width2=h0-l0))
    for label,a,b in [('full',lo,hi),('adj',l0,h0)]:
        s[label+'_on']=(a>=threshold)
        s[label+'_off']=(b<threshold)
        s[label+'_fixed']=(a>=threshold)|(b<threshold)
    # Loss ratio one false alarm to four missed alarms.
    s['loss']=np.where(p>=threshold,1-y.astype(float),4*y)
    s['alert']=p>=threshold
    return s

def run_one(data,paths,seeds,skip_bounds=False):
    raw,truth,u=prep(data)
    h=truth.shape[-1]
    q=repair(raw)
    full=event_curves(q)
    metrics=[lossrow(full,truth,'full')]
    for k in [2,4,8]:
        if k<h:metrics.append(lossrow(event_curves(repair(raw,k)),truth,'mem'+str(k)))
    iid=independence(np.diagonal(q[:,1],axis1=1,axis2=2))
    metrics.append(lossrow(event_curves(iid),truth,'iid'))
    for s in seeds:
        for name,p in simulated(data,q,paths,s):
            if name=='schaake' and s!=seeds[0]:continue
            metrics.append(lossrow(p,truth,name,s))
    risks=risk_intervals(q,truth,full) if not skip_bounds else pd.DataFrame()
    ii,jj=np.triu_indices(h,k=1)
    change=np.abs(q[:,:,ii,jj]-raw[:,:,ii,jj])
    rate=(change>1e-6).mean(axis=(1,2))
    if not skip_bounds:
        risks['fraction_repaired']=rate
        risks['mean_change']=change.mean(axis=(1,2))
        risks['max_change']=change.max(axis=(1,2))
    return pd.concat(metrics),risks

def summary(metrics,risks,dest):
    numeric=['duration','count','first','k1','k2','k4','k8']
    agg=metrics.groupby(['method','source'])[numeric].mean()
    agg.to_csv(dest/'per_source.csv')
    byseed=metrics.groupby(['method','source','seed','threshold'])[numeric].mean()
    byseed.to_csv(dest/'per_seed.csv')
    gm=np.exp(np.log(agg).groupby(level='method').mean())
    gm.to_csv(dest/'macro_geometric.csv')
    change=((agg.loc['full']/agg.loc['mem2'])-1)*100
    target=gm.loc[['mem2','rank_ar1','ask_twice'],'duration'].idxmin()
    print('Macro (geometric) losses\n',gm.round(6))
    print('% vs adjacent\n',change.round(2).to_string())
    print('Strongest prespecified comparator',target,'full reduction %',round((1-gm.loc['full','duration']/gm.loc[target,'duration'])*100,3),
          'wins',sum(agg.loc['full','duration']<agg.loc[target,'duration']))
    if not risks.empty:
        table=risks.groupby('source').mean(numeric_only=True)
        table.to_csv(dest/'bounds_by_source.csv')
        print('Mean over sources\n',table.mean().round(5).to_string())
        print('Width reduction',round(1-table.width.mean()/table.width2.mean(),4))
        print('Ambiguous subset',risks.loc[~risks.adj_fixed,['full_fixed','width','width2','actual','p','loss']].mean().round(5))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',type=Path,default=Path('local/e1'))
    a.add_argument('--dest',type=Path,default=Path('local/e1scores'))
    a.add_argument('--summary',type=Path,default=Path(__file__).parent/'results')
    a.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS))
    a.add_argument('--paths',type=int,default=1024)
    a.add_argument('--sources',nargs='+',default=SOURCES)
    a.add_argument('--skip-bounds',action='store_true')
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    args.summary.mkdir(exist_ok=True,parents=True)
    metrics=[]; bounds=[]
    for src in args.sources:
        t=time.perf_counter()
        with np.load(args.input/(src+'.npz')) as archive:
            data=dict(archive)
        score,risks=run_one(data,args.paths,args.seeds,args.skip_bounds)
        score['source']=src
        score.to_csv(args.dest/(src+'.csv.gz'),index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
        if not risks.empty:
            risks['source']=src;risks['case']=np.arange(len(risks))
            risks.to_csv(args.dest/(src+'-bounds.csv.gz'),index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
        metrics.append(score);bounds.append(risks)
        print(src,round(time.perf_counter()-t,2),'s',flush=True)
    summary(pd.concat(metrics),pd.concat(bounds),args.summary)
