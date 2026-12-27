"""Forward-pass audit for reusable sampling designs on the S1 development contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from experiments.paths.offline import designs
from experiments.paths.probe import load, draw, verify
from experiments.innovation.probe import SOURCES

D, M, NREP, NREF = 32, 16, 12, 512
METHODS = ('iid','ordinary','time','time4','arbitrary','antithetic','native','native_time',
           'sobol','sobol_time','anti_latin','anti_latin_time')


def lhs(rng, m, d, r, anti=False):
    """Jittered Gaussian Latin design, optionally paired with exact negatives."""
    if anti:
        assert not m % 2 and r == d
        # First of each pair gets a distinct reflected bin pair per coordinate.
        slot = np.argsort(rng.random((m//2, d)), axis=0)
        u = (slot + rng.random((m//2, d))) / m
        x = ndtri(u) * rng.choice([-1.,1.], size=(m//2, d))
        y = np.concatenate([x, -x])
        return rng.permutation(y,axis=0)
    slot = np.argsort(rng.random((m, r)), axis=0)
    active = ndtri((slot + rng.random((m,r)))/m)
    return np.concatenate([active, rng.normal(size=(m,d-r))], axis=1)


def generate(name, seed, m=M, d=D):
    import torch
    from pathfm.sampling import stratified_gaussian
    rng = np.random.default_rng(seed)
    spec = designs(d)
    if name == 'iid':
        return rng.normal(size=(m,d))
    if name == 'antithetic':
        x = rng.normal(size=(m//2,d))
        return rng.permutation(np.concatenate([x,-x]), axis=0)
    if name in spec:
        basis,r = spec[name]
        return lhs(rng,m,d,r) @ basis.T
    if name.startswith('sobol'):
        engine = qmc.Sobol(d=d, scramble=True, bits=52, rng=rng)
        u = engine.random_base2(m.bit_length()-1)
        if not (u>0).all() or not (u<1).all():
            raise ArithmeticError('Sobol Gaussian inversion at a boundary')
        x = ndtri(u)
    elif name.startswith('native'):
        gen = torch.Generator(device='cpu')
        gen.manual_seed(int(rng.integers(2**62)))
        x = stratified_gaussian(1, m, d, device='cpu', generator=gen)[0].numpy()
    elif name.startswith('anti_latin'):
        x = lhs(rng,m,d,d,True)
    else:
        raise KeyError(name)
    return x @ spec['time'][0].T if name.endswith('_time') else x


def check_designs():
    for j,key in enumerate(METHODS):
        z=generate(key,[355,j,7])
        np.testing.assert_array_equal(z,generate(key,[355,j,7]))
        assert z.shape==(M,D) and np.isfinite(z).all()
        basis,r=designs()[key] if key in designs() else (
            designs()['time'] if key.endswith('_time') else designs()['ordinary'])
        if key not in ('iid','antithetic'):
            cells=np.floor(M*ndtr(z @ basis[:,:r]))
            np.testing.assert_array_equal(np.sort(cells,axis=0),
                                          np.repeat(np.arange(M)[:,None],r,axis=1))
        if key.startswith('anti') or key.startswith('native'):
            np.testing.assert_allclose(z.sum(0),0.,atol=5.e-6)
    return len(METHODS)


def inputs(src_idx,case):
    stats={}
    z=[]
    for j,key in enumerate(METHODS):
        early=time.process_time()
        x=np.stack([generate(key,[164413,src_idx,case,j,r]) for r in range(NREP)])
        stats[key]=time.process_time()-early
        z.append(x.reshape(-1,D))
    ref=np.random.default_rng([91192,src_idx,case]).normal(size=(NREF,D))
    result=np.concatenate([*z,ref],axis=0).astype(np.float32)
    assert np.isfinite(result).all()
    return result,stats


def save_case(dest,src,case,z,y,stats):
    x=y[:-NREF].reshape(len(METHODS),NREP,M,D)
    target=dest/f'{src}_{case}.npz'
    temp=target.with_suffix('.partial.npz')
    np.savez_compressed(temp,methods=np.array(METHODS),samples=x,reference=y[-NREF:],
                        digest=hashlib.sha256(z.tobytes()).hexdigest(),
                        times=np.array([stats[key] for key in METHODS]))
    temp.replace(target)

def grouping_test(model):
    # Synthetic contexts only, no S1 efficacy measurements.
    z=np.random.default_rng(411).normal(size=(2,128,D)).astype(np.float32)
    x=np.arange(96,dtype=np.float32)
    h=np.stack([np.sin(x/5),np.cos(x/10)])
    big=draw(model,h,z)
    atom=draw(model,h,z[:,16:32].copy())
    np.testing.assert_allclose(big[:,16:32],atom,atol=2.e-4,rtol=1.e-4)
    return float(np.max(np.abs(big[:,16:32]-atom)))


def run(args):
    import torch
    torch.manual_seed(781)
    torch.set_num_threads(1)
    args.dest.mkdir(exist_ok=True,parents=True)
    metadata={'scipy':scipy.__version__,'designs_checked':check_designs()}
    model,meta=load(size=args.model)
    metadata.update(meta,checks=verify(model),batch_error=grouping_test(model),
                    methods=METHODS,m=M,repeats=NREP,ref=NREF,horizon=D)
    print(metadata,flush=True)
    (args.dest/'model.json').write_text(json.dumps(metadata,indent=2))
    if args.verify_only:return
    for src in args.sources:
        i=SOURCES.index(src)
        with np.load(args.root/(src+'.npz')) as file:
            x=file['x']
        for case in range(0,len(x),2):
            selected=[j for j in (case,case+1)
                      if not (args.dest/f'{src}_{j}.npz').exists()]
            if not selected:continue
            noise,times=zip(*(inputs(i,j) for j in selected))
            z=np.stack(noise)
            start=time.process_time()
            clock=time.perf_counter()
            out=[]
            for first in range(0,z.shape[1],128):
                out.append(draw(model,x[selected],z[:,first:first+128].copy()))
            y=np.concatenate(out,axis=1)
            assert y.shape==z.shape
            seconds=time.process_time()-start
            wall=time.perf_counter()-clock
            for j,row,values,stats in zip(selected,z,y,times):
                save_case(args.dest,src,j,row,values,stats)
            record=dict(src=src,cases=selected,seconds=seconds,wall=wall,paths=int(y.size/D))
            with (args.dest/'costs.jsonl').open('a') as f:
                print(json.dumps(record),file=f)
            print(record,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--dest',type=Path,default=Path('local/s3'))
    a.add_argument('--root',type=Path,default=Path('local/s1'))
    a.add_argument('--model',choices=['125m','300m'],default='125m')
    a.add_argument('--sources',nargs='+',choices=SOURCES,default=SOURCES)
    a.add_argument('--verify-only',action='store_true')
    run(a.parse_args())

