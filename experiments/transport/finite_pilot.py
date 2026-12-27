"""Monte Carlo audit for the locked T3 program. No reuse of T2 Monte Carlo rows."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from experiments.transport.rank import suite, observe, L, FORMATS
from experiments.transport.model import PILOT

N, BLOCK = 16384, 256


def width(x, span, delta=.05/6):
    n = len(x)
    term = np.log(2/delta)
    return float(np.sqrt(2*np.var(x, ddof=1)*term/n) + 7*span*term/(3*(n-1)))


def summarize(x):
    return {'mean':float(x.mean()), 'se':float(x.std(ddof=1)/np.sqrt(len(x))),
            'sha256':hashlib.sha256(np.ascontiguousarray(x)).hexdigest()}


def run(args, name):
    f, q, caps, digest = suite(args.root, name)
    latent = np.random.default_rng(30751)
    bits = np.random.default_rng(30752)
    t0 = time.process_time()
    start = time.perf_counter()
    parts, errors, counts = [], [], []
    for i in range(0, N, BLOCK):
        x = latent.normal(size=(BLOCK,q.d))
        ranks = bits.integers(0,L,size=(q.steps,BLOCK,q.dim),dtype=np.uint16)
        batch, err, iters = observe(f, q, caps, x, ranks)
        parts.append(batch)
        errors.append(err)
        counts.append(iters)
        if (i+BLOCK)%4096 == 0:
            print(name, i+BLOCK, 'CPU',round(time.process_time()-t0,1), flush=True)
    data = {k:np.concatenate([row[k] for row in parts]) for k in parts[0]}
    if not all(np.isfinite(v).all() for v in data.values()):
        raise FloatingPointError('nonfinite observations')
    args.cache.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.cache/f'{name}.npz',**data)
    result = dict(name=name,n=N,digest=digest,seed_x=30751,seed_dither=30752,
                  max_residual=max(errors),iterations=max(counts),rho=q.rho,
                  seconds=time.perf_counter()-start,cpu=time.process_time()-t0,
                  rms=float(np.sqrt(data['dither_mse'].mean()/data['base_ms'].mean())),
                  summary={k:summarize(v.astype(float)) for k,v in data.items()})
    for fmt in FORMATS:
        key = fmt+'_upper'
        if not ((data[key]>=0)&(data[key]<=1)).all():
            raise ValueError('invalid deficit range')
        result['summary'][key]['eb_width'] = width(data[key],1)
    return result

def combine(args, name):
    result = json.loads((args.dest/f'{name}_finite.json').read_text())
    rows = []
    for i in range(0,131072,4096):
        with np.load(args.baseline/f'{name}-{i}.npz', allow_pickle=False) as inp:
            rows.append({k:inp[k] for k in inp.files if k.endswith(('_lower','_upper'))})
    out = {'name': name}
    for fmt in FORMATS:
        key = fmt+'_upper'
        lower = np.concatenate([r[fmt+'_lower'] for r in rows])
        weight = np.concatenate([r[key] for r in rows])
        assert len(lower)==131072 and np.all((lower<=1)&(lower>=-100.-1.e-10))
        hi = result['summary'][key]
        s = float(lower.mean())-width(lower,101)
        u = hi['mean']+hi['eb_width']
        out[fmt] = dict(n_static=len(lower),n_dither=result['n'],static=summarize(lower),
                        weight=summarize(weight),dither=hi,static_lower=s,dither_upper=u,
                        difference_lower=s-u,dither_rms=result['rms'],
                        passes=(s-u > .031 and hi['mean']<.01 and result['rms']<.02))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--tasks',choices=PILOT,nargs='+',default=list(PILOT))
    p.add_argument('--cache',type=Path,default=Path('local/t3'))
    p.add_argument('--dest',type=Path,default=Path(__file__).parent/'results')
    args = p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    for name in args.tasks:
        if args.baseline is None:
            result = run(args, name)
            tag = 'finite'
        else:
            result = combine(args, name)
            tag = 'contrast'
        (args.dest/f'{name}_{tag}.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result,flush=True)

