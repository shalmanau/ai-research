"""T5a generator, outcome-only group auditor and stratified AUC inference."""
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from experiments.transport.reuse import generate,calibrated,collect,SCORES
from experiments.transport.rank import suite,report,FORMATS
from experiments.transport.model import PILOT

B, GROUPS, CAL = 64, 256, 4096
SIZES = (16,32,64)
ROOT = Path(__file__).parent/'results'/'reuse'


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def acquire(root, task, dest, cache):
    idx = list(PILOT).index(task)
    finite,proxy,caps,digest = suite(root,task)
    start = time.perf_counter()
    first = time.process_time()
    start_cost = first
    metadata = dict(name=task,digest=digest,dim=proxy.d,steps=proxy.steps,group=B,
                    groups=GROUPS,calibration=CAL,caps=caps.tolist(),arms={})
    mats = {}
    for i,(tag,n) in enumerate(zip(('cal','fresh','shared'),(CAL,GROUPS*B,GROUPS*B))):
        y,clip = generate(finite,proxy,idx,i,n)
        mats[tag] = y
        now = time.process_time()
        metadata['arms'][tag] = dict(clipped=int(clip.sum()),n=n,hash=checksum(y),cpu=now-start_cost)
        print(task,tag,n,'generated in',round(now-start_cost,2),'CPU',flush=True)
        start_cost = now
    banks = {}
    for fmt in FORMATS:
        cal = report(mats['cal'],fmt)
        bank = calibrated(proxy,caps,cal)
        now = time.process_time()
        metadata[fmt] = dict(cal_cpu=now-start_cost)
        start_cost = now
        for tag in ('fresh','shared'):
            scores = collect(proxy,caps,report(mats[tag],fmt),bank)
            if scores.shape!=(GROUPS,len(SIZES),len(SCORES)) or not np.isfinite(scores).all():
                raise ArithmeticError('invalid score array')
            now = time.process_time()
            metadata[fmt][tag] = dict(cpu=now-start_cost,hash=checksum(scores))
            banks[fmt+'_'+tag] = scores
            print(task,fmt,tag,'scored in',round(now-start_cost,2),'CPU',flush=True)
            start_cost = now
    metadata.update(total_cpu=time.process_time()-first,wall=time.perf_counter()-start)
    cache.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(cache/f'{task}.npz',**mats)
    rows = []
    for fmt in FORMATS:
        for tag in ('fresh','shared'):
            data = banks[fmt+'_'+tag]
            for i,v in enumerate(data):
                for size,g in zip(SIZES,v):
                    rows.append(','.join(map(str,[fmt,tag,i,size,*g])))
    (dest/f'{task}_groups.csv').write_text(','.join(['format','arm','group','size',*SCORES])+
                                           '\n'+'\n'.join(rows)+'\n')
    (dest/f'{task}_meta.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return banks


def auc(a,b,w_a,w_b):
    mat = (a[:,None]>b).astype(float) + .5*(a[:,None]==b)
    est = float(mat.mean())
    repeat = ((w_a@mat)*w_b).sum(1)
    return est,repeat


def analyze(task,dest,banks=None):
    if banks is None:
        import pandas as pd
        frame = pd.read_csv(dest/f'{task}_groups.csv',float_precision='round_trip')
        meta = json.loads((dest/f'{task}_meta.json').read_text())
        banks = {}
        for (fmt,tag),g in frame.groupby(['format','arm']):
            values = g.sort_values(['group','size'])[list(SCORES)].to_numpy().reshape(
                (GROUPS,len(SIZES),len(SCORES)))
            assert checksum(values)==meta[fmt][tag]['hash']
            banks[fmt+'_'+tag] = values
    idx = list(PILOT).index(task)
    rng = np.random.default_rng(77002+idx)
    w = rng.multinomial(GROUPS,np.full(GROUPS,1/GROUPS),size=(2,4000))/GROUPS
    out = {}
    for fmt in FORMATS:
        for i,size in enumerate(SIZES):
            data,boot = [],[]
            for j in range(len(SCORES)):
                a = banks[fmt+'_shared'][:,i,j]
                b = banks[fmt+'_fresh'][:,i,j]
                val,reps = auc(a,b,w[0],w[1])
                data.append(val)
                boot.append(reps)
            boot = np.asarray(boot)
            lower = float(np.quantile(boot[0],.05/3))
            controls = data[0]-max(data[3:])
            phase = data[0]-max(data[1:3])
            stats = dict(auc=dict(zip(SCORES,data)),lower=lower,
                         lower_mcdiarmid=float(data[0]-np.sqrt(np.log(3/.05)/GROUPS)),
                         raw_gap=controls,phase_gap=phase,
                         raw_gap_lower=float(np.quantile(boot[0]-boot[3:].max(0),.05/3)),
                         phase_gap_lower=float(np.quantile(boot[0]-boot[1:3].max(0),.05/3)),
                         pass_gate=(data[0]>=.85 and lower>.75 and controls>=.1),
                         damping=(phase>=.03))
            out[f'{fmt}_{size}'] = stats
    (dest/f'{task}_metrics.json').write_text(json.dumps(out,indent=2)+'\n')
    print(task, out['fixed20_64'],flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path)
    p.add_argument('--cache',type=Path,default=Path('local/t5'))
    p.add_argument('--dest',type=Path,default=ROOT)
    p.add_argument('--tasks',choices=PILOT,nargs='+',default=list(PILOT))
    p.add_argument('--recompute',action='store_true')
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    results = []
    for task in args.tasks:
        groups = None if args.recompute else acquire(args.root,task,args.dest,args.cache)
        results.append(analyze(task,args.dest,groups)['fixed20_64'])
    if len(results)==3:
        print('Promote',sum(s['pass_gate'] for s in results)>=2,
              'damping',sum(s['damping'] for s in results)>=2)

