"""Build the EUPPBench development or confirmation data, never both implicitly."""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd

from .weather_data import arrays, COUNTRIES, DATES, SPLITS
from .weather_solver import counts,run_flow,PairLP
from .runs import flows,independence,repair,event_curves
from .bounds import sharp_adjacent
from .robust import RunPolytope
from .sparse import elementary

H,K,M=20,4,51
ALERTS={'t2m':[('freeze',lambda a:a<273.15),('warm',lambda a:a>291.15)],
        'tcc':[('cloud',lambda a:a>=.875)]}


def occurred(binary,k):
    return np.lib.stride_tricks.sliding_window_view(binary,k,axis=-1).all(-1).any(-1)


def entropy(q,k):
    f=flows(q)
    total=f.sum(-1)
    n,_,h=total.shape
    alive=np.zeros((n,2,h+1))
    alive[:,:,0]=total[:,:,0]
    for i in range(h):
        for b in (0,1):
            stop=min(h,i+k-1) if b else h
            proportion=np.divide(alive[:,b,i],total[:,b,i],out=np.zeros(n),where=total[:,b,i]>0)
            alive[:,1-b,i+1:stop+1]+=proportion[:,None]*f[:,b,i,i:stop]
    return np.clip(1.-alive[:,:,-1].sum(1),0.,1.)


def endpoints(table,lp):
    q=table/M
    data=run_flow(table,M,K)
    adj=lp.apply(table,M)
    data['adj_lo'],data['adj_hi']=adj.T
    simple=elementary(q,K)
    data['elem_lo'],data['elem_hi']=simple.T
    data['best_lo']=np.maximum(data['elem_lo'],data['packing'])
    data['best_hi']=data['elem_hi']
    data['stage_lo']=data['packing']
    data['stage_hi']=np.minimum(1.,data['expected'])
    data['adj_mid']=adj.mean(axis=1)
    data['mid']=.5*(data['lo']+data['hi'])
    data['full_entropy']=entropy(q,K)
    data['adj_entropy']=entropy(repair(q,2),K)
    data['iid']=entropy(independence(np.diagonal(q[:,1],axis1=1,axis2=2)),K)
    for name in ['adj','elem','best','cap','cap1','stage']:
        assert np.all(data[name+'_lo']<=data['lo']+1e-8),name
        assert np.all(data[name+'_hi']>=data['hi']-1e-8),name
    assert np.all(data['lo']<=data['full_entropy']+1e-8)
    assert np.all(data['hi']>=data['full_entropy']-1e-8)
    return data


def diagnostics(f,o,field):
    # Hourly offsets at the same valid time should agree across consecutive issues.
    a,b=o[:-1,4:],o[1:,:-4]
    both=np.isfinite(a)&np.isfinite(b)
    result={'f_missing':int((~np.isfinite(f)).sum()),'o_missing':int((~np.isfinite(o)).sum()),
        'pairs':int(both.sum()),'unequal':int((np.abs(a[both]-b[both])>1.e-6).sum())}
    for key,v in [('f',f),('o',o)]:
        use=v[np.isfinite(v)]
        result[key+'_min']=float(use.min()) if use.size else np.nan
        result[key+'_max']=float(use.max()) if use.size else np.nan
        if not use.size:continue
        if field=='t2m':
            assert use.min()>165 and use.max()<350,(key,field,use.min(),use.max())
        else:
            assert use.min()>-.001 and use.max()<1.001,(key,field,use.min(),use.max())
    return result


def group(f,o,tag,op,sid,country,dates,lp,reference):
    valid=np.isfinite(f).all(axis=(1,2))
    if not valid.any():return pd.DataFrame()
    table=counts(op(f[valid]))
    # No member trajectories or observations are given to the reconstruction methods.
    result=endpoints(table,lp)
    df=pd.DataFrame(result)
    df['date']=dates[valid]
    df['country']=country
    df['sid']=sid
    df['event']=tag
    # Open the strictly empirical outcome and the observed weather only after inference.
    df['raw']=occurred(op(f[valid]),K).mean(axis=-1)
    present=np.isfinite(o[valid]).all(axis=-1)
    df['actual']=np.where(present,occurred(op(o[valid]),K),np.nan)
    eps=1.e-8
    assert np.all((df.lo<=df.raw+eps)&(df.hi>=df.raw-eps))
    for lab in ['','adj_','elem_','best_','cap_','cap1_','stage_']:
        lo,hi=df[lab+'lo'],df[lab+'hi']
        df[lab+'width']=hi-lo
        df[lab+'invariant']=(lo>=.2-eps)|(hi<.2-eps)
        assert not (df[lab+'invariant']&((lo>=.2-eps)!=(df.raw>=.2))).any()
    df['hard']=~df.adj_invariant
    df['mixed']=(df.raw>0)&(df.raw<1)
    df['nontrivial']=df.fixed_trim>0
    df['checked']=False
    # Verify a real example per station and variable using a separate LP in run masses.
    ids=np.flatnonzero(df.hard.to_numpy())
    i=ids[0] if ids.size else 0
    base=table[i]/M
    external=reference.identified(base)
    np.testing.assert_allclose(external,df[['lo','hi']].to_numpy()[i],atol=1.e-8)
    np.testing.assert_allclose(sharp_adjacent(base[None],K)[0],df[['adj_lo','adj_hi']].to_numpy()[i],atol=1.e-8)
    np.testing.assert_allclose(event_curves(base[None])[0,0,K-1],df.full_entropy.iat[i],atol=1e-9)
    df.loc[i,'checked']=True
    return df


def run(split,root,countries):
    dest=root/split
    dest.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    lp=PairLP(H,K)
    reference=RunPolytope(H,K)
    integers=np.arange(M+1)
    np.testing.assert_array_equal(np.rint(np.round(integers/M,2)*M),integers)
    dates=DATES[SPLITS[split]]
    for country in countries:
        stats=[];data=[]
        for sid,field,f,o in arrays(country,split):
            info=diagnostics(f,o,field)
            info.update(sid=sid,country=country,field=field,origins=len(f),
                        valid=int(np.isfinite(f).all(axis=(1,2)).sum()))
            stats.append(info)
            for tag,op in ALERTS[field]:
                data.append(group(f,o,tag,op,sid,country,dates,lp,reference))
        out=pd.concat(data,ignore_index=True)
        out.to_parquet(dest/f'{country}.parquet',index=False)
        pd.DataFrame(stats).to_csv(dest/f'{country}_coverage.csv',index=False)
        print(split,country,len(out),int(out.checked.sum()),round(time.perf_counter()-t0,2),'s',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=SPLITS,required=True)
    p.add_argument('--root',type=Path,default=Path('local/e4'))
    p.add_argument('--countries',nargs='+',choices=COUNTRIES,default=COUNTRIES)
    args=p.parse_args()
    run(args.split,args.root,args.countries)

