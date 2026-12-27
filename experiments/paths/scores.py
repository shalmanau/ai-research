"""Falsification screen. No access to realized future y during direction scoring."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from experiments.innovation.probe import SOURCES


def features(y):
    return {'total':y.sum(-1),'peak':y.max(-1),
            'sustained':np.lib.stride_tricks.sliding_window_view(y,4,axis=-1).min(-1).max(-1),
            'ramp':np.abs(np.diff(y,axis=-1)).max(-1)}


def normal_score(f):
    m=f.shape[-1]
    return ndtri((rankdata(f,axis=-1)-.5)/m)


def corr(x,y):
    if np.std(y)<1.e-14 or np.std(x)<1.e-14:return 0.
    return float(np.corrcoef(x,y)[0,1])


def ridge(z,y):
    centered=z-z.mean(0)
    # Fixed positive penalty. No data-based regularization search.
    return np.linalg.solve(centered.T@centered+np.eye(z.shape[1])*len(y)*.10,
                           centered.T@(y-y.mean()))


def crossfit(z,y):
    result=np.zeros_like(y)
    for i in range(4):
        test=np.arange(len(y))%4==i
        result[test]=z[test]@ridge(z[~test],y[~test])
    return result


def score(root):
    data={}
    for src in SOURCES:
        with np.load(root/(src+'.npz')) as file:
            data[src]=(file['z'].astype(float),features(file['paths'].astype(float)))
    rows=[]
    for name in ['total','peak','sustained','ramp']:
        pooled={}
        for src,(noise,targets) in data.items():
            f=normal_score(targets[name])
            pooled[src]=np.einsum('nmd,nm->d',noise,f)/f.size
        for src,(noise,targets) in data.items():
            transfer=np.mean([v for key,v in pooled.items() if key!=src],axis=0)
            for i,(z,y) in enumerate(zip(noise,normal_score(targets[name]))):
                t=np.arange(z.shape[1])+.5
                dc=corr(z.mean(-1),y)
                cos1=corr(z@np.cos(t*np.pi/z.shape[1]),y)
                cos4=corr(z@np.cos(t*4*np.pi/z.shape[1]),y)
                alt=corr(z[:,::2].sum(-1)-z[:,1::2].sum(-1),y)
                fit=corr(crossfit(z,y),y)
                th=corr(z@transfer,y)
                rows.append(dict(source=src,case=i,target=name,dc_r=dc,dc=dc**2,
                                cos1=cos1**2,cos4=cos4**2,alt=alt**2,
                                transfer=th**2,crossfit=fit**2,delta=fit**2-dc**2,
                                r_held=fit,zero=bool(not np.ptp(y))))
    return pd.DataFrame(rows)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('local/s1'))
    a.add_argument('--dest',type=Path,default=Path(__file__).parent/'results')
    args=a.parse_args();args.dest.mkdir(exist_ok=True,parents=True)
    data=score(args.root)
    scores=data.groupby('target').median(numeric_only=True).drop(columns='case')
    data.to_csv(args.dest/'S1_scores.csv',index=False)
    data.groupby(['source','target']).median(numeric_only=True).drop(columns='case').to_csv(args.dest/'S1_domain.csv')
    scores.to_csv(args.dest/'S1_median.csv')
    print(scores.round(5).to_string())
    print('Fixed temporal basis',scores.loc['total','dc']>.3)
    print('Conditional direction',scores.loc['total','delta']>=.1)

