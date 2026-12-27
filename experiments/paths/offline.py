"""Estimate finite-sample sampling risk of multiple Latin designs from one iid log.

Distances can be scalar absolute differences (CDF risk), averages over
coordinates, or other negative-type distances with an energy interpretation.
Only the *unscaled* risk estimates are unbiased, under ideal continuous draws.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.fft import dct
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from experiments.paths.scores import features
from experiments.innovation.probe import SOURCES


def designs(d=32):
    """Orthonormal columns. First r are stratified, remaining columns are iid."""
    b = dct(np.eye(d), norm='ortho', axis=-1)
    q, _ = np.linalg.qr(np.random.default_rng(129).normal(size=(d, d)))
    return {
        'dc': (b, 1),
        'time4': (b, 4),
        'time': (b, d),
        'cos1': (b[:, [1, 0, *range(2, d)]], 1),
        'ordinary': (np.eye(d), d),
        'arbitrary': (q, d),
    }


def bins(z, m, design):
    basis, r = design
    return np.minimum(m - 1, (m * ndtr(z @ basis[:, :r])).astype(np.int32))


def pair_weight(z, m, design):
    """Off-diagonal density ratio q_2 / (p x p) of a jittered LHS design."""
    if m < 2:
        raise ValueError('m must be at least two')
    cells = bins(z, m, design)
    r = cells.shape[1]
    # Cheaper memory use than building the entire N x N x r cube.
    ok = np.ones((len(z), len(z)), dtype=bool)
    for col in cells.T:
        ok &= col[:, None] != col
    np.fill_diagonal(ok, False)
    return (m / (m - 1))**r * ok


def ucenter(d):
    """U-center a symmetric hollow matrix, possibly batched."""
    n = d.shape[-1]
    if n < 4:
        raise ValueError('U-centering needs four iid pairs of inputs and outputs')
    rows = d.sum(-1, keepdims=True)
    total = rows.sum(-2, keepdims=True)
    result = d - (rows + rows.swapaxes(-1, -2))/(n-2) + total/((n-1)*(n-2))
    i = np.arange(n)
    result[..., i, i] = 0.
    return result


def estimate(d, w, m, centered=None):
    """Return iid risk, raw and U-centered estimates of the candidate's risk."""
    n = w.shape[-1]
    if centered is None:
        centered = ucenter(d)
    iid = .5 * d.sum(axis=(-2, -1)) / (m * n * (n - 1))
    coef = (m - 1) / (2 * m)
    raw = iid - coef * ((w - 1.) * d).sum(axis=(-2, -1)) / (n * (n - 1))
    control = iid - coef * ((w - 1.) * centered).sum(axis=(-2, -1)) / (n * (n - 3))
    return iid, raw, control


def score(root):
    for src in SOURCES:
        with np.load(root / (src + '.npz')) as file:
            noise = file['z'].astype(float)
            paths = file['paths'].astype(float)
        for case, (z, out) in enumerate(zip(noise, paths)):
            target = features(out)
            d = {k:np.abs(f[:, None] - f) for k, f in target.items()}
            d['marginal'] = cdist(out, out, metric='cityblock') / out.shape[1]
            dist = np.stack(list(d.values()))
            centered = ucenter(dist)
            for m in [16, 8, 32]:
                for name, spec in designs(z.shape[1]).items():
                    w = pair_weight(z, m, spec)
                    iid, raw, control = estimate(dist, w, m, centered)
                    for i, t in enumerate(d):
                        denom = iid[i] if iid[i] > 0 else np.nan
                        yield dict(source=src, case=case, target=t, m=m, design=name,
                                   iid=iid[i], raw=raw[i], control=control[i],
                                   naive=raw[i]/denom, ratio=control[i]/denom,
                                   negative=control[i]<0, degenerate=not (iid[i]>0))


def main(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    frame = pd.DataFrame(score(root))
    frame.to_csv(dest / 'S2_context.csv', index=False)
    by = ['m','target','design']
    metrics = ['ratio','naive','negative','degenerate']
    domain = frame.groupby(by + ['source'])[metrics].mean()
    domain.to_csv(dest / 'S2_domain.csv')
    stats = domain.groupby(level=by).mean()
    estimates = domain.ratio.unstack('source')
    loo = estimates.rsub(estimates.sum(axis=1), axis=0)/(len(SOURCES)-1)
    stats['loo_min'] = loo.min(axis=1)
    stats['loo_max'] = loo.max(axis=1)
    stats['domain_sd'] = estimates.std(axis=1)
    stats.to_csv(dest / 'S2_summary.csv')
    print(stats.ratio.unstack('design').round(3))
    t = stats.loc[(16,'total')]
    print(t.round(4))
    print('Pass primary', t.loc['dc','ratio'] <= .70 and
          t.loc['dc','ratio'] <= .80 * t.loc['ordinary','ratio'])


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--root', type=Path, default=Path('local/s1'))
    a.add_argument('--dest', type=Path, default=Path(__file__).parent / 'results')
    args = a.parse_args()
    main(args.root, args.dest)
