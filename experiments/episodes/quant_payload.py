"""Actual stream byte counts for communication alternatives, preserving row order."""
import zlib
import numpy as np
import pandas as pd
from pathlib import Path
from . import quant as q
from .quant_eval import ROOT,K,decisions


def bits(x,b):
    if (x<0).any() or (x>=1<<b).any():
        raise ValueError('bad code value')
    return ((x[...,None] >> np.arange(b-1,-1,-1)) & 1).astype(np.uint8)


def record(label,x,n):
    flat=np.packbits(x)
    buf=flat.tobytes()
    compressed=zlib.compress(buf,level=6)
    assert zlib.decompress(compressed)==buf
    return dict(code=label,n=n,raw_bits_per_row=x.size/n,bytes=len(buf),
                zlib_bytes=len(compressed),zlib_bits_per_row=8*len(compressed)/n)


def summary(root,m):
    x=np.load(root/'inputs.npy')
    df=pd.read_parquet(root/'keys.parquet')
    primary='hard' if root.name=='weather' else 'mixed'
    c,h=q.frontiers(x,K,(m+4)//5)
    n=c.shape[1]
    l,r,_=q.intervals(n,K)
    tri=(c[:,r]>=l).astype(np.uint8)+(h[:,r]>=l).astype(np.uint8)
    streams={'one_frontier':q.frontier_bits(c),
             'two_frontiers':np.c_[q.frontier_bits(c),q.frontier_bits(h)],
             'tri_state':bits(tri,2).reshape(len(x),-1),
             'original':bits(x,m.bit_length()).reshape(len(x),-1)}
    records=[]
    for group,mask in [('all',np.ones(len(df),dtype=bool)),(primary,df[primary].to_numpy())]:
        idx=np.where(mask)[0]
        for label,stream in streams.items():
            records.append(dict(subset=group,**record(label,stream[mask],len(idx))))
        for method in ('nearest','gap','joint','constrained','phase'):
            out=np.load(root/f'{method}_15.npy')[mask]
            valid=out[:,0]>=0
            t=bits(np.maximum(out,0),4).reshape(len(out),-1)
            if method in ('constrained','phase'):
                original=streams['original'][mask]
                buf=np.zeros((len(idx),1+original.shape[-1]),dtype=np.uint8)
                buf[:,0]=valid
                buf[~valid,1:]=original[~valid]
                buf[valid,1:t.shape[1]+1]=t[valid]
                lengths=np.where(valid,t.shape[1],original.shape[1])
                t=buf[np.arange(buf.shape[1])<=lengths[:,None]]
                label=method+'_fallback'
            else:
                label=method
            records.append(dict(subset=group,**record(label,t,len(idx))))
            if method=='joint':
                sidecar=np.c_[t,streams['one_frontier'][mask]]
                records.append(dict(subset=group,**record('joint_and_frontier',sidecar,len(idx))))
    return pd.DataFrame(records)


if __name__=='__main__':
    dest=Path(__file__).parent/'results'/'quant'
    for panel,m in [('weather',51),('pathfm',128)]:
        t=summary(ROOT/panel,m)
        print(t.round(3).to_string(index=False))
        t.to_csv(dest/(panel+'_payload.csv'),index=False)
