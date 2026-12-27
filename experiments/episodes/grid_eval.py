"""Preserve original all-period decisions at equal numeric payloads."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import grid as g, quant as q
from .quant_eval import errors, ROOT, K


def _evaluate(root,x,df,m,output):
    n=(x.shape[-1]+1)//2
    source_t=(m+4)//5
    c,h=q.frontiers(x,K,source_t)
    req=g.requirements(c,K)
    fixed,free=g.minimal(req)
    assert (fixed<=m).all()
    groups={'all':np.ones(len(x),dtype=bool),'mixed':df.mixed.to_numpy()}
    if 'hard' in df:
        groups['hard']=df.hard.to_numpy()
        for event in df.event.unique():
            groups['hard_'+event]=((df.event==event)&df.hard).to_numpy()
    else:
        groups['variable_table']=df.variable_table.to_numpy()
    size=1024
    records=[]
    cost=[]
    hist=[]
    for group,mask in groups.items():
        for label,metric in [('fixed',fixed),('remapped',free)]:
            v,counts=np.unique(metric[mask],return_counts=True)
            hist.extend(dict(subset=group,method=label,min_R=a,count=b)
                        for a,b in zip(v,counts))
    for r in [15,7,31]:
        print(root.name,r,flush=True)
        t=(r+4)//5
        feasible=g.capacity(req,r,t)
        np.testing.assert_array_equal(feasible,fixed<=r)
        ok={}
        score={}
        for label in ('joint','gap','half','nearest','shift_search'):
            base=pd.read_parquet(root/f'{label}_{r}.parquet')
            ok[label]=(~base.infeasible&~base.any_change).to_numpy()
            score[label]=base
        for label in ('constrained','phase'):
            start=time.process_time()
            out=g.encode(x,K,m,r,source_t,t,shared=(label=='phase'))
            end=time.process_time()
            cost.append(dict(method=label,grid=r,rows=len(x),cpu_seconds=end-start,
                             us_per_table=(end-start)*1.e6/len(x)))
            valid=out[:,0]>=0
            assert np.all(out[~valid]==-1)
            assert q.check(out[valid],K,r).all()
            if label=='constrained':
                np.testing.assert_array_equal(valid,feasible)
            else:
                assert not (valid&~feasible).any()
                assert not (ok['gap']&~valid).any()
                assert not (ok['half']&~valid).any()
            cm,hm=q.frontiers(out[valid],K,t)
            np.testing.assert_array_equal(cm,c[valid])
            np.testing.assert_array_equal(hm,h[valid])
            # Exclude fallback rows via a separate mask for analyses
            # restricted to the compressed grid.
            out[~valid]=0
            result=pd.concat([errors(x[i:i+size],m,out[i:i+size],r)
                              for i in range(0,len(x),size)],ignore_index=True)
            assert not result.any_change[valid].any()
            assert (result.primary[valid]>=score['joint'].primary[valid]).all()
            if label=='phase':
                assert (result.primary[valid]>=score['constrained'].primary[valid]).all()
            result['valid']=valid
            result.to_parquet(root/f'{label}_{r}.parquet',index=False)
            out[~valid]=-1
            np.save(root/f'{label}_{r}.npy',out)
            ok[label]=valid
            score[label]=result
        for name,mask in groups.items():
            nrows=int(mask.sum())
            if not nrows:continue
            base_bits=x.shape[1]*m.bit_length()
            grid_bits=x.shape[1]*r.bit_length()
            for label,valid in ok.items():
                comp=valid&mask
                pair=mask&feasible
                e=score[label]
                # Average and worst distortion if every failure sends exact counts.
                total_error=e.primary[comp].sum()
                row=dict(subset=name,grid=r,method=label,n=nrows,
                         feasible=int(comp.sum()),preserved=comp.sum()/nrows,
                         orig_bits=base_bits,numeric_bits=grid_bits,
                         sidecar_bits=grid_bits+2*n,
                         fallback_bits=1+base_bits+(grid_bits-base_bits)*comp.sum()/nrows,
                         fallback_primary=total_error/nrows,
                         fallback_worst=e.primary[comp].max() if comp.any() else 0,
                         risk_mae_fallback=e.risk_mae[comp].sum()/nrows,
                         compressed_primary=e.primary[comp].mean(),
                         joint_paired=score['joint'].primary[comp].mean(),
                         constrained_paired=score['constrained'].primary[comp].mean(),
                         primary_on_feasible=e.primary[pair].mean() if label!='phase' else np.nan,
                         risk_mae_on_feasible=e.risk_mae[pair].mean() if label!='phase' else np.nan)
                records.append(row)
        pd.DataFrame(records).to_csv(output/(root.name+'_grid.csv'),index=False)
    pd.DataFrame(cost).to_csv(output/(root.name+'_grid_times.csv'),index=False)
    pd.DataFrame(hist).to_csv(output/(root.name+'_grid_hist.csv'),index=False)
    shown=pd.DataFrame(records)
    target='hard' if root.name=='weather' else 'mixed'
    print(shown[(shown['subset']==target)&(shown.grid==15)][['method','n','preserved',
        'compressed_primary','joint_paired','fallback_bits','fallback_worst']].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    dest=Path(__file__).parent/'results'/'quant'
    for label,m in [('pathfm',128),('weather',51)]:
        root=ROOT/label
        table=np.load(root/'inputs.npy')
        data=pd.read_parquet(root/'keys.parquet')
        _evaluate(root,table,data,m,dest)

