"""Paired scoring of S3 direct draws. Direct reference may give negative risks."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from experiments.paths.scores import features
from experiments.paths.offline import ucenter, designs, bins
from experiments.innovation.probe import SOURCES

LOGGED = ('ordinary', 'time', 'time4', 'arbitrary')


def selfdist(values):
    """Mean absolute distance within the last dimension, including diagonal."""
    k = values.shape[-1]
    weight = 2*np.arange(k) - (k-1)
    return 2*((np.sort(values, axis=-1)-values[..., :1])@weight) / (k*k)


def crossdist(values, ref):
    """Mean absolute distance to a reference distribution for scalar values."""
    y = np.sort(ref-ref[0])
    x = values-ref[0]
    n = len(y)
    s = np.r_[0., np.cumsum(y)]
    i = np.searchsorted(y, x)
    return ((2*i-n)*x+s[-1]-2*s[i])/n


def direct_risk(samples, reference):
    """[design, repetition, draw, coordinate] vs [iid reference, coordinate].

    Returns iid estimate, per-repeat risk against independent draws, and a
    variance-only sensitivity using draws from disjoint repetitions.
    """
    a,r,m,d = samples.shape
    n = len(reference)
    assert reference.shape == (n,d) and n>1 and r>1
    within = selfdist(samples.swapaxes(-1,-2)).mean(-1)
    pooled = selfdist(samples.reshape(a,r*m,d).swapaxes(-1,-2)).mean(-1)
    between = (r*pooled-within.mean(-1))/(r-1)
    var = .5*(between-within.mean(-1))
    cross = np.mean([crossdist(samples[...,j],reference[:,j]) for j in range(d)],axis=0)
    yy = selfdist(reference.T).mean()*n/(n-1)
    return .5*yy/m, cross.mean(-1)-.5*within-.5*yy, var


def vector_views(a):
    return {**{k:v[...,None] for k,v in features(a).items()}, 'marginal':a}


def anova(z, y, m=16):
    """Exploratory leading-order LHS risk using S1 logged iid pairs only."""
    n = len(z)
    distance = np.stack([cdist(a,a,metric='cityblock')/a.shape[-1]
                         for a in vector_views(y).values()])
    v = .5*distance.sum((-2,-1))/(n*(n-1))
    u = ucenter(distance)
    rows = {}
    for key in LOGGED:
        index = bins(z,m,designs(z.shape[-1])[key])
        match = (index[:,None,:]==index[None,:,:]).sum(-1)
        h = m*match-index.shape[1]
        main = -.5*(u*h).sum((-2,-1))/(n*(n-3))
        rows[key] = (1.-main/np.where(v>0,v,np.nan))
    return rows


def read(root, previous):
    meta = json.loads((root/'model.json').read_text())
    hashes, timing = [], []
    rows = []
    for src in SOURCES:
        with np.load(previous/f'{src}.npz') as f:
            z = f['z'].astype(float)
            y = f['paths'].astype(float)
        for case in range(8):
            with np.load(root/f'{src}_{case}.npz') as f:
                methods = list(f['methods'])
                data, reference, times = f['samples'], f['reference'], f['times']
                assert data.shape == (12,12,16,32) and reference.shape == (512,32)
                assert np.isfinite(data).all() and np.isfinite(reference).all()
                assert methods == meta['methods']
                hashes.append(dict(source=src,case=case,noise=str(f['digest']),
                              samples=hashlib.sha256(data.tobytes()).hexdigest(),
                              ref=hashlib.sha256(reference.tobytes()).hexdigest()))
            vs = vector_views(data.astype(float))
            vr = vector_views(reference.astype(float))
            estimate = anova(z[case], y[case])
            timing.extend([dict(source=src,case=case,design=name,
                                cpu_per_set_ms=times[i]*1000/12) for i,name in enumerate(methods)])
            for j,k in enumerate(vs):
                mu, per, variance = direct_risk(vs[k],vr[k])
                denom = mu if mu>0 else np.nan
                for a,name in enumerate(methods):
                    ratio = per[a].mean()/denom
                    rows.append(dict(source=src,case=case,target=k,design=name,
                        iid_ref=mu,degenerate=int(mu<=0),reference_risk=per[a].mean(),
                        reference_ratio=ratio,negative=int(ratio<0),
                        repeat_sd=per[a].std(ddof=1)/denom,
                        variance_ratio=variance[a]/denom,
                        anova_ratio=(estimate[name][j] if name in estimate else np.nan)))
    return pd.DataFrame(rows),pd.DataFrame(hashes),pd.DataFrame(timing)


def compare(root, previous, dest):
    frame, hashes, timing = read(root,previous)
    outline = pd.read_csv(dest/'S2_context.csv')
    keys = ['source','case','target','design']
    cols = ['ratio','naive']
    estimates = outline.query('m == 16')[keys+cols].rename(columns={'ratio':'s2_ratio'})
    frame = frame.merge(estimates,on=keys,how='left',validate='one_to_one')
    frame.to_csv(dest/'S3_context.csv',index=False)
    hashes.to_csv(dest/'S3_hashes.csv',index=False)
    timing.groupby('design').cpu_per_set_ms.describe().to_csv(dest/'S3_timing.csv')
    metrics = ['reference_ratio','variance_ratio','repeat_sd','negative','degenerate',
               's2_ratio','naive','anova_ratio']
    idx = ['target','design']
    domain = frame.groupby(idx+['source'])[metrics].mean()
    agg = domain.groupby(level=idx).mean()
    agg['domain_sd'] = domain.reference_ratio.groupby(level=idx).std()
    agg['conditional_repeat_se'] = np.sqrt(
        (frame.repeat_sd**2).groupby([frame[i] for i in idx]).sum()/12)/80
    for target in ('s2_ratio','naive','anova_ratio'):
        for data in [agg, domain]:
            data[target+'_delta'] = data[target]-data.reference_ratio
            data[target+'_sign_error'] = ((data[target]>1)!=(data.reference_ratio>1)).astype(float)
            data.loc[data[target].isna(),target+'_sign_error'] = np.nan
        agg[target+'_domain_mae'] = domain[target+'_delta'].abs().groupby(level=idx).mean()
        agg[target+'_domain_sign_errors'] = domain[target+'_sign_error'].groupby(
            level=idx).sum(min_count=1)
    domain.to_csv(dest/'S3_domain.csv')
    agg.to_csv(dest/'S3_summary.csv')
    primary = agg.loc['total'].loc[list(LOGGED)]
    t = primary.loc['time']
    b = primary.loc['ordinary']
    def order(name):
        return bool((t[name]-b[name])*(t.reference_ratio-b.reference_ratio)>0)
    largest = float(primary.s2_ratio_delta.abs().max())
    costs = pd.read_json(root/'costs.jsonl',lines=True)
    decision = dict(s2_max_error=largest,s2_order_correct=order('s2_ratio'),
                    passes=(largest<.075 and order('s2_ratio')),
                    anova_max_error=float(primary.anova_ratio_delta.abs().max()),
                    anova_order_correct=order('anova_ratio'),
                    degenerate_count=int(frame.degenerate.sum()),
                    contexts=len(hashes),paths=int(costs.paths.sum()),
                    cpu_s=float(costs.seconds.sum()),wall_s=float(costs.wall.sum()))
    assert decision['contexts']==80 and decision['paths']==80*(512+12*12*16)
    (dest/'S3_decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(agg.reference_ratio.unstack('target').round(3))
    print(primary[['reference_ratio','variance_ratio','s2_ratio','anova_ratio']].round(4))
    print(decision)


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path('local/s3'))
    a.add_argument('--previous',type=Path,default=Path('local/s1'))
    a.add_argument('--dest',type=Path,default=Path(__file__).parent/'results')
    args = a.parse_args()
    compare(args.root, args.previous, args.dest)

