"""Evaluate the fixed E6/E7 protocol on the reused exploratory panels."""
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from . import quant as q
from .bands import display_bands
from .weather_data import COUNTRIES, arrays, DATES, SPLITS
from .weather_eval import ALERTS
from ..innovation.probe import SOURCES

K = 4
ROOT = Path('local/e6')


def weather():
    records, data = [], []
    for country in COUNTRIES:
        frame = pd.read_parquet(Path('local/e4/test')/f'{country}.parquet')
        records.append(frame[['country','sid','date','event','hard','stage_lo','stage_hi','raw']])
        offset = 0
        for sid, field, f, _ in arrays(country, 'test'):
            valid = np.isfinite(f).all(axis=(1,2))
            dates = DATES[SPLITS['test']][valid]
            for tag, op in ALERTS[field]:
                part = frame.iloc[offset:offset+len(dates)]
                assert (part.event==tag).all() and (part.sid==sid).all()
                np.testing.assert_array_equal(part.date.to_numpy(), dates)
                x = q.extract(op(f[valid]), K)
                low, high = q.all_bounds(x, K, 51)
                np.testing.assert_allclose(low[:,16]/51, part.stage_lo, atol=1e-10)
                np.testing.assert_allclose(high[:,16]/51, part.stage_hi, atol=1e-10)
                data.append(x)
                offset += len(dates)
        assert offset == len(frame)
    df = pd.concat(records, ignore_index=True)
    assert len(df) == 133590 and df.hard.sum() == 14097
    return np.concatenate(data), df, 51


def pathfm():
    records, data = [], []
    for src in SOURCES:
        with np.load(Path('local/s1')/(src+'.npz')) as file:
            paths, hist = file['paths'], file['x_eval']
        for quantile in [.25,.5,.75]:
            p = np.quantile(hist, quantile, axis=1)
            event = paths > p[:, None, None]
            counts = q.extract(event, K)
            data.append(counts)
            # Use empirical event probability for screening degeneracies only.
            raw = np.lib.stride_tricks.sliding_window_view(event,K,axis=-1).all(-1).any(-1).mean(-1)
            records.extend(dict(source=src,case=j,event=str(quantile),raw=value)
                           for j,value in enumerate(raw))
    return np.concatenate(data), pd.DataFrame(records), 128


def decisions(l,u,m):
    return (5*l >= m).astype(np.int8) + (5*u >= m).astype(np.int8)


def validate_alerts(x, l, u, m):
    n = (x.shape[-1]+1)//2
    left, right, _ = q.intervals(n, K)
    c, h = q.frontiers(x,K,(m+4)//5)
    bits = q.frontier_bits(c)
    packed = np.packbits(bits)
    unpacked = np.unpackbits(packed,count=bits.size).reshape(bits.shape)
    dc, dh = q.decode_bits(unpacked,K)
    np.testing.assert_array_equal(dc, c)
    np.testing.assert_array_equal(dh, h)
    np.testing.assert_array_equal(dc[:,right]>=left,5*u>=m)
    np.testing.assert_array_equal(dh[:,right]>=left,5*l>=m)
    return packed


def errors(x,m,released,r):
    n = (x.shape[-1]+1)//2
    l, u = q.all_bounds(x,K,m)
    a, b = q.all_bounds(released,K,r,clip=True)
    ok = q.check(released,K,r)
    diff = np.abs(x*r-released*m)
    dl = np.abs(l*r-a*m)
    du = np.abs(u*r-b*m)
    state = decisions(l,u,m)
    change = decisions(a,b,r)!=state
    true_risk = np.maximum(dl.max(-1),du.max(-1))
    scale = m*r
    result = pd.DataFrame(dict(
        infeasible=~ok, numerical_inversion=(a>b).any(-1),
        primary=np.maximum(diff.max(-1),true_risk)/scale, risk=true_risk/scale,
        entry_max=diff.max(-1)/scale, entry_mae=diff.mean(-1)/scale,
        risk_mae=(dl.mean(-1)+du.mean(-1))/(2*scale),
        any_change=change.any(-1), fraction_change=change.mean(-1),
        full_change=change[:,n-1], full_risk=(dl[:,n-1]+du[:,n-1])/(2*scale)))
    return result


def display_error(x,m,r):
    n=(x.shape[-1]+1)//2
    rounded=q.release(x,K,m,r,'nearest')
    unique,idx=np.unique(rounded,axis=0,return_inverse=True)
    bounds=np.array([display_bands(K,z[:n],z[n:],m,bins=r).range() for z in unique])[idx]
    l,u=q.all_bounds(x,K,m)
    full=np.stack([l[:,n-1],u[:,n-1]],axis=-1)
    assert (bounds[:,0]<=full[:,0]).all() and (bounds[:,1]>=full[:,1]).all()
    def invariant(b):
        return (b[:,0]*5>=m)|(b[:,1]*5<m)
    return dict(grid=r,n=len(x),unique=len(unique),original=invariant(full).sum(),
                retained=invariant(bounds).sum(),width=(full[:,1]-full[:,0]).mean()/m,
                rounded=(bounds[:,1]-bounds[:,0]).mean()/m)


def encode(x,m,r):
    timings=[]
    candidates={}
    for method in ('nearest',*q.METHODS):
        tic=time.process_time()
        out=q.release(x,K,m,r,method)
        elapsed=time.process_time()-tic
        candidates[method]=out
        timings.append(dict(rows=len(x),grid=r,method=method,cpu_seconds=elapsed,
                            us_per_table=elapsed*1e6/len(x)))
    return candidates,timings

def evaluate(x,df,m,label,dest,grids):
    n=(x.shape[-1]+1)//2
    size=1024
    (ROOT/label).mkdir(exist_ok=True,parents=True)
    np.save(ROOT/label/'inputs.npy',x)
    df['variable_table']=((x>0)&(x<m)).any(axis=1)
    df['mixed']=(df.raw>0)&(df.raw<1)
    df.to_parquet(ROOT/label/'keys.parquet',index=False)
    alert=bytearray()
    for i in range(0,len(x),size):
        tmp=x[i:i+size]
        l,u=q.all_bounds(tmp,K,m)
        alert.extend(validate_alerts(tmp,l,u,m).tobytes())
    assert len(alert)==(2*n*len(x)+7)//8
    (ROOT/label/'alerts.bin').write_bytes(alert)
    print(label,'frontiers verified',len(x)*n*(n+1)//2,'queries',
          len(alert),'bytes',flush=True)
    timing=[]
    displays=[]
    output=[]
    groups={'all':np.ones(len(x),dtype=bool),'mixed':df.mixed.to_numpy(),
            'variable_table':df.variable_table.to_numpy()}
    if label=='weather':
        groups['hard']=df.hard.to_numpy()
        for event in df.event.unique():
            groups['hard_'+event]=((df.event==event)&df.hard).to_numpy()
    else:
        for event in df.event.unique():
            groups['variable_table_'+event]=((df.event==event)&df.variable_table).to_numpy()
    for r in grids:
        outputs,times=encode(x,m,r)
        timing.extend(times)
        errs={}
        for method,out in outputs.items():
            errs[method]=pd.concat([errors(x[i:i+size],m,out[i:i+size],r)
                                    for i in range(0,len(x),size)],ignore_index=True)
            z=errs[method]
            if method!='nearest':
                assert not z.infeasible.any() and not z.numerical_inversion.any()
            if method in ('gap','shift_search','joint'):
                assert (z.primary<=((2*n-1)/(2*n))/r+1e-14).all()
            if method=='half':
                assert (z.primary<1/r).all()
            if method=='endpoints':
                assert (z.risk<=((2*n-3)/(2*n-2))/r+1e-14).all()
            z.to_parquet(ROOT/label/f'{method}_{r}.parquet',index=False)
            np.save(ROOT/label/f'{method}_{r}.npy',out)
        for method,z in errs.items():
            if method!='nearest':
                assert (errs['joint'].primary<=z.primary).all()
                assert (errs['entries'].entry_max<=z.entry_max).all()
                assert (errs['endpoints'].risk<=z.risk).all()
            if method in ('gap','half'):
                assert (errs['shift_search'].primary<=z.primary).all()
        nearest_valid=~errs['nearest'].infeasible.to_numpy()
        for key,mask in groups.items():
            for restrict,sel in [('all',mask),('nearest_feasible',mask&nearest_valid)]:
                if not sel.any():continue
                for method,z in errs.items():
                    sub=z.loc[sel]
                    output.append(dict(panel=label,subset=key,condition=restrict,grid=r,
                            method=method,n=len(sub),**sub.mean().to_dict(),
                            worst=sub.primary.max(),p95=sub.primary.quantile(.95),
                            worst_risk=sub.risk.max(),
                            joint_optimal=(sub.primary==errs['joint'].primary[sel]).mean()))
        pd.DataFrame(output).to_csv(dest/(label+'_quant.csv'),index=False)
        pd.DataFrame(timing).to_csv(dest/(label+'_timing.csv'),index=False)
        print(label,r,'encoders evaluated',round(sum(t['cpu_seconds'] for t in times),3),
              'CPU seconds',flush=True)
    if label=='weather':
        for r in grids:
            displays.append(display_error(x[df.hard.to_numpy()],m,r))
            print('Conservative full period',displays[-1],flush=True)
        pd.DataFrame(displays).to_csv(dest/'weather_bands.csv',index=False)
    return pd.DataFrame(output)


def main(args):
    args.dest.mkdir(exist_ok=True,parents=True)
    for name in args.panels:
        x,df,m={'weather':weather,'pathfm':pathfm}[name]()
        metrics=evaluate(x,df,m,name,args.dest,args.grids)
        chosen='hard' if name=='weather' else 'mixed'
        show=metrics[(metrics['subset']==chosen)&(metrics.condition=='all')&(metrics.grid==15)]
        print(name,chosen)
        print(show[['method','n','infeasible','primary','risk_mae','any_change',
                    'full_change','worst','joint_optimal']].round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dest',type=Path,default=Path(__file__).parent/'results'/'quant')
    a.add_argument('--panels',nargs='+',choices=['pathfm','weather'],default=['pathfm','weather'])
    a.add_argument('--grids',nargs='+',type=int,default=[15,7,31])
    main(a.parse_args())

