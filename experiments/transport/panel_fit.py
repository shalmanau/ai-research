"""T4. Freeze train and validation selections before running the dither simulations."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from experiments.transport.panel_data import RAW, split, sha
from experiments.transport.model import checkpoint, NeuralMap
from transport import Flow, train_snapshots
from transport_fit import score, save

SEEDS = (1201,3527,5381)
HERE = Path(__file__).parent
DEST = HERE/'results'/'panel'
MODELS = Path('local/t4/models')


def train(name, seed, root=MODELS, dest=DEST):
    start = time.perf_counter()
    cpu = time.process_time()
    tr,va,te,meta = split(name)
    lookup = json.loads((HERE/'results'/'t4_split.json').read_text())
    expected = next(row for row in lookup if row['name']==name)
    if meta['raw_sha']!=expected['raw_sha'] or meta['idx_sha']!=expected['idx_sha']:
        raise ValueError('split changed')
    records = []
    root.mkdir(exist_ok=True,parents=True)
    for it,w,loss in train_snapshots(tr,seed):
        flow = Flow(w)
        if flow.lipschitz_step >= .58:
            raise ArithmeticError('contraction certificate')
        val = score(flow,va)
        file = f'{name}-{seed}-{it}.npz'
        np.savez(root/file,**w)
        row = dict(step=it,loss=loss,validation=val,file=file,hashes={k:sha(v) for k,v in w.items()},
                   contraction=flow.lipschitz_step)
        print(name,seed,it,'val',round(val['nll_d'],5),'cpu',round(time.process_time()-cpu,1),
              flush=True)
        records.append(row)
    best = min(records,key=lambda z:z['validation']['nll_d'])
    w,digest = checkpoint(root,name,seed,best['step'],pinned=False)
    assert {k:sha(v) for k,v in w.items()}==best['hashes']
    test = score(Flow(w),te)
    student = NeuralMap(w,True)
    result = dict(name=name,seed=seed,records=records,step=best['step'],selected_digest=digest,
                  raw_sha=meta['raw_sha'],whitened_sha=meta['whitened_sha'],test=test,
                  w8_step=student.rho,seconds=time.perf_counter()-start,cpu=time.process_time()-cpu)
    save(dest/f'{name}-{seed}-fit.json', result)
    print(name,seed,'chosen',best['step'],'test gain per dim',round(test['gain_d'],5),
          'CPU',round(result['cpu'],2),flush=True)
    return result


def frozen(name,seed,root=MODELS,dest=DEST):
    result = json.loads((dest/f'{name}-{seed}-fit.json').read_text())
    step = result['step']
    w,digest = checkpoint(root,name,seed,step,pinned=False)
    assert {k:sha(v) for k,v in w.items()}==next(
        q['hashes'] for q in result['records'] if q['step']==step)
    return w, result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tasks',nargs='+',choices=RAW,default=list(RAW))
    p.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    for task in args.tasks:
        for seed in args.seeds:
            if args.resume and (DEST/f'{task}-{seed}-fit.json').exists():
                frozen(task,seed)
                continue
            train(task,seed)

