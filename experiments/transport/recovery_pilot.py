"""One-row evidence for recovery on the fixed H10b reports."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import beta
from experiments.transport.recovery import (
    dither_trial,smooth_trial,stochastic_trial,bounds,gaussian,report)
from experiments.transport.rank import suite
from experiments.transport.model import PILOT
from transport_fit import split,digest,save

METHODS = ('dither','stochastic','triangular','gaussian')
FORMATS = ('binary16','fixed20')
TRIALS, BLOCK = 16, 256
DELTA = .05/(3254*2*4)
ROOT = Path(__file__).parent/'results'/'recovery'


def limits(count):
    return .5*np.where(count==0,0.,beta.ppf(DELTA,np.maximum(1,count),TRIALS-count+1))


def intake(hub,name,fmt):
    with chdir(hub):
        _,_,test,info = split(name)
    f,q,caps,dg = suite(hub/'models/H8',name)
    c = report(test,fmt)
    assert c.dtype==np.float32 and len(test) in (1430,1229,595)
    lo,hi,valid = bounds(c,fmt)
    z,jac = f.ref.pull(c.astype(float),rtol=4.e-15)
    scale = gaussian(z)-jac
    if not np.isfinite(scale).all():
        raise ArithmeticError('bad reference scale')
    return (f,q,caps),(c,lo,hi,valid,scale),dict(name=name,format=fmt,n=len(c),digest=dg,
                  heldout_sha256=digest(test),center_sha256=digest(c),valid=int(valid.sum()),
                  max_inverse_residual=f.ref.inverse_worst_residual)


def trials(models,data,idx,fmt,method):
    f,q,caps = models
    c,lo,hi,valid,scale = data
    seed = [88291,idx,FORMATS.index(fmt),METHODS.index(method)]
    points,rng = (np.random.default_rng(seed+[i]) for i in [0,1])
    target = np.tile(np.flatnonzero(valid),TRIALS)
    bits = np.zeros((TRIALS,len(c)),np.uint8)
    weights = np.full(bits.shape,-np.inf)
    flags = np.empty(len(target),np.uint8)
    raw = np.empty(len(target))
    for pos in range(0,len(target),BLOCK):
        part = slice(pos,pos+BLOCK)
        rows = target[part]
        y = lo[rows]+points.random((len(rows),q.d))*(hi[rows]-lo[rows])
        arg = f,q,caps,y,c[rows],fmt,scale[rows],rng
        if method=='dither':
            ok,tie,r = dither_trial(*arg)
        elif method=='gaussian':
            ok,tie,r = smooth_trial(*arg)
        else:
            ok,tie,r = stochastic_trial(*arg,2 if method=='stochastic' else 3)
        if np.isnan(r).any() or np.isposinf(r).any():
            raise FloatingPointError('invalid trial weight')
        # A tiny guard against arithmetic ambiguity at the acceptance threshold.
        accept = ok & (~tie) & (r>=np.log(.5)+1.e-10)
        flags[part] = ok.astype(np.uint8)+2*tie+4*accept
        raw[part] = r
    bits[:,valid] = flags.reshape((TRIALS,-1))
    weights[:,valid] = raw.reshape((TRIALS,-1))
    return bits,weights


def table(flags,selection):
    ok = np.any(flags&1,axis=0)&selection
    counts = np.sum((flags&4)>0,axis=0)
    lower = limits(counts)
    return dict(total=int(selection.sum()),positive=int(ok.sum()),
                certified={str(cut):int(((lower>cut)&selection).sum())
                           for cut in (.01,.05,.1)},
                ties=int(((flags[:,selection]&2)>0).sum()),
                hist=np.bincount(counts[selection],minlength=TRIALS+1).tolist())


def compute(args,task,fmt):
    models,values,meta = intake(args.hub,task,fmt)
    for method in args.methods:
        stem = f'{task}-{fmt}-{method}'
        path = args.cache/(stem+'.npz')
        dst = args.dest/(stem+'.json')
        if args.resume and dst.exists() and path.exists():
            previous = json.loads(dst.read_text())
            stored = np.load(path,allow_pickle=False)
            assert all(digest(stored[k])==v for k,v in previous['hashes'].items())
            assert previous['heldout_sha256']==meta['heldout_sha256']
            continue
        start = time.perf_counter()
        init = time.process_time()
        flags,w = trials(models,values,list(PILOT).index(task),fmt,method)
        summary = table(flags,np.ones(meta['n'],dtype=bool))
        hashes = dict(flags=digest(flags),logw=digest(w))
        np.savez_compressed(path,flags=flags,logw=w)
        result = dict(**meta,method=method,summary=summary,hashes=hashes,
                      seconds=time.perf_counter()-start,cpu=time.process_time()-init)
        save(dst,result)
        print(stem,summary['positive'],summary['certified'],'cpu',round(result['cpu'],2),flush=True)


def combine(args,task,fmt):
    base = json.loads((args.hub/f'results/H10/{task}-{fmt}.json').read_text())
    static = np.array(base['verdicts'])
    controlled = np.zeros(len(static),bool)
    controlled[base['controlled_indices']] = True
    assert (static[controlled]==0).all() and controlled.sum()==base['selected']['controlled']
    out = dict(name=task,format=fmt,n=len(static),controlled=int(controlled.sum()),
               unresolved=int((static<0).sum()),alpha=DELTA,
               thresholds=limits(np.arange(TRIALS+1)).tolist(),methods={})
    for method in METHODS:
        stem = f'{task}-{fmt}-{method}'
        calc = json.loads((args.dest/(stem+'.json')).read_text())
        assert calc['heldout_sha256']==base['heldout_sha256']
        with np.load(args.cache/(stem+'.npz'),allow_pickle=False) as bank:
            assert all(digest(bank[k])==v for k,v in calc['hashes'].items())
            flags = bank['flags']
        assert table(flags,np.ones(len(static),bool))==calc['summary']
        s = table(flags,controlled)
        n = s['certified']['0.01']
        s['rate_all'] = n/len(static)
        s['rate_controlled'] = n/max(1,s['total'])
        s['clears'] = s['rate_all']>=(.10 if fmt=='binary16' else .25) and s['rate_controlled']>=.90
        out['methods'][method] = s
    save(args.dest/f'{task}-{fmt}-joint.json',out)
    print(task,fmt,out['controlled'],[x['certified']['0.01'] for x in out['methods'].values()],
          out['methods']['dither']['clears'],flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hub',type=Path,required=True)
    p.add_argument('--dest',type=Path,default=ROOT)
    p.add_argument('--cache',type=Path,default=Path('local/t8'))
    p.add_argument('--tasks',choices=PILOT,nargs='+',default=list(PILOT))
    p.add_argument('--formats',choices=FORMATS,nargs='+',default=FORMATS)
    p.add_argument('--methods',choices=METHODS,nargs='+',default=METHODS)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--combine',action='store_true')
    args=p.parse_args()
    args.hub = args.hub.resolve()
    args.dest.mkdir(exist_ok=True,parents=True)
    args.cache.mkdir(exist_ok=True,parents=True)
    for fmt in args.formats:
        for task in args.tasks:
            if args.combine:
                combine(args,task,fmt)
            else:
                compute(args,task,fmt)

