"""Recompute I1 on saved forecasts. All methods use the same frozen marginals."""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.innovation.dependence import factors, sample, scores
from experiments.innovation.probe import SOURCES

def evaluate_source(src,path,dest,paths,seeds,do_energy=True):
    with np.load(path) as arch:
        data={k:v.astype(float) for k,v in arch.items()}
    y,x,q=data['y'],data['x'],data['q']
    n,h=y.shape
    crossings=int((np.diff(q,axis=-1)<0).any(-1).sum())
    q=np.sort(q,axis=-1)
    ff=factors(data)
    for name,f in ff.items():
        np.testing.assert_allclose(np.sum(f*f,axis=-1),1.,atol=1.e-10,err_msg=name)
    metrics=[];diagnostics=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        eps=rng.standard_normal(size=(n,paths,h))
        scale=rng.chisquare(8,size=(n,paths,1))
        for name,f in ff.items():
            chunks=[]
            for first in range(0,n,48):
                z=slice(first,first+48)
                sim=sample(q[z],x[z],f[z],eps[z],None if name=='iid' else scale[z])
                batch=scores(sim,y[z],energy=do_energy)
                assert all(np.isfinite(v).all() for v in batch.values())
                chunks.append(pd.DataFrame(batch))
            df=pd.concat(chunks,ignore_index=True)
            df['index']=np.arange(n)
            df['method']=name; df['source']=src; df['seed']=seed
            metrics.append(df)
    rec=pd.concat(metrics,ignore_index=True)
    rec.to_csv(dest/(src+'.csv.gz'),index=False,float_format='%.10g',compression={'method':'gzip','mtime':0})
    for method,f in ff.items():
        cov=f@f.transpose(0,2,1)
        for k in (1,2,4,8,12,16,23):
            if k>=h:continue
            u=np.diagonal(cov,offset=k,axis1=-2,axis2=-1).mean(1)
            diagnostics.append(dict(method=method,source=src,lag=k,mean=u.mean(),median=np.median(u),
                                    q10=np.quantile(u,.1),q90=np.quantile(u,.9),crossings=crossings))
    return rec,pd.DataFrame(diagnostics)

def summarize(rec):
    cols=[m for m in ['sum','max','ramp','energy','variogram','adjacent'] if m in rec]
    bysource=rec.groupby(['method','source'])[cols].mean()
    changes=bysource.div(bysource.loc['ask_twice'],level='source')
    table=(np.exp(np.log(changes).groupby('method').mean())-1)*100
    wins=(changes<1).groupby('method').sum()
    return bysource,table,wins

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--input',type=Path,default=Path('local/i1'))
    a.add_argument('--dest',type=Path,default=Path('local/i1scores'))
    a.add_argument('--summary',type=Path,default=Path(__file__).parent/'results')
    a.add_argument('--seeds',type=int,nargs='+',default=[73,101,913])
    a.add_argument('--paths',type=int,default=128)
    a.add_argument('--sources',nargs='+',default=SOURCES)
    args=a.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    args.summary.mkdir(exist_ok=True,parents=True)
    runs=[];diag=[]
    for src in args.sources:
        t=time.perf_counter()
        table,dg=evaluate_source(src,args.input/(src+'.npz'),args.dest,args.paths,args.seeds)
        print(src,round(time.perf_counter()-t,2),'s',flush=True)
        runs.append(table);diag.append(dg)
    rec=pd.concat(runs)
    rec.groupby(['seed','method','source']).mean(numeric_only=True).drop(columns='index').to_csv(args.summary/'per_seed.csv')
    pd.concat(diag).to_csv(args.summary/'diagnostics.csv',index=False)
    bysource,table,wins=summarize(rec)
    bysource.to_csv(args.summary/'by_source.csv')
    table.to_csv(args.summary/'change_percent.csv')
    wins.to_csv(args.summary/'wins.csv')
    print('Percent change relative to AskTwice, negative favors the row.\n',table.round(3))
    print(wins)
    print(((bysource.loc['response']/bysource.loc['ask_twice']-1)*100).round(2))
