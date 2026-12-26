"""Export inference-only states. Check heldout matches and time actual shortened models."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','PHASE_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import math,json,csv,collections,argparse,time
import phase,deploy
import torch as t
from torch.nn import functional as F
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=Path('../data/loop'))
parser.add_argument('--fold',type=Path,default=Path('results/ring/fold'))
parser.add_argument('--out',type=Path,default=Path('results/ring/deploy'))
parser.add_argument('--trials',type=int,default=21)
args=parser.parse_args()
args.out.mkdir(exist_ok=True,parents=True)
CONFIGS=((6,'teacher'),(5,'fold'),(4,'raw'),(4,'bias'),(4,'fold'),(4,'fold4096'),(3,'raw'),(3,'fold'))
t.set_grad_enabled(False)

def build(seed,depth,method):
    name=f'compact-s{seed}-d{depth}-{method}.pt'
    src=args.source/f'loop-tied-s{seed}.pt'
    w=t.load(src,weights_only=True,map_location='cpu')
    before=sum(p.numel() for p in w.values())
    assert before==49856
    if method!='teacher' and method!='raw':
        file=args.fold/f'fold-tied-s{seed}-d{depth}.pt'
        settings=t.load(file,weights_only=True,map_location='cpu')
        chosen=settings[method]
        if method=='bias':
            w['last.bias']=w['blocks.0.3.bias']+chosen
        else:
            W,b=chosen
            w['last.weight']=(w['blocks.0.3.weight']+W.T).contiguous()
            w['last.bias']=w['blocks.0.3.bias']+b
    package=dict(depth=depth,method=method,seed=seed,format=1,weights=w)
    t.save(package,args.out/name)
    loaded=deploy.load(args.out/name)
    assert all(t.equal(p,loaded['weights'][k]) for k,p in w.items())
    return loaded

def crop(x,model):
    r=deploy.radius(model)
    return x[:,128-r:384+r]

def costs(pkg,n):
    d=pkg['depth'];R=deploy.radius(pkg)
    rows=2*n
    length=n+2*R
    for j in range(d-1):
        length-=1<<j
        rows+=length
    assert rows==(d+1)*n+2*R*(d-2)+d+1
    return rows*16384

def check(pkg,tests):
    seed=pkg['seed'];depth=pkg['depth'];method=pkg['method'];R=deploy.radius(pkg)
    file=args.fold/f'fold-tied-s{seed}-d{4 if depth==6 else depth}.npz'
    ref=dict(np.load(file))
    worst=0.
    for split,(x,g) in tests.items():
        assert np.array_equal(ref[split+'_docs'],g)
        subset=np.arange(0,len(g),16)
        sample=crop(x[subset],pkg)
        y=sample[:,R:-R].long()
        out=deploy.logits(pkg,sample)
        hit=(out.argmax(-1)==y).float().mean(1)
        bits=F.cross_entropy(out.flatten(0,1),y.flatten(),reduction='none').view_as(y).mean(1)/math.log(2)
        stats=t.stack((hit,bits),1).numpy()
        expected=ref[split+'_'+method][subset,:2]
        assert np.array_equal(stats[:,0],expected[:,0])
        worst=max(worst,float(np.max(np.abs(stats-expected))))
    assert worst<1e-4,worst
    # Change every target position separately for a shortened 32-position output.
    raw=tests['pg'][0][:1,128-R:160+R].repeat(32,1).long()
    before=deploy.logits(pkg,raw)
    j=t.arange(32)
    raw[j,j+R]=(raw[j,j+R]+79)%256
    after=deploy.logits(pkg,raw)
    assert t.equal(before[j,j],after[j,j])
    # Cropping and batching must not change any central output.
    window=tests['wiki'][0][:2,:200]
    big=deploy.logits(pkg,window)
    narrow=deploy.logits(pkg,window[:,12:180])
    crop_error=float((narrow-big[:,12:180-2*R]).abs().max())
    assert crop_error<1e-4,crop_error
    return dict(seed=seed,depth=depth,method=method,radius=R,params=sum(v.numel() for v in pkg['weights'].values()),
                mac_256=costs(pkg,256),per_position_limit=(depth+1)*16384,
                direct_max_error=worst,crop_max_error=crop_error,changed_centers=32,eval_windows=2*len(subset))

def timeit(models,tests):
    rng=np.random.default_rng(12875)
    data=tests['pg'][0].long()
    for pkg in models:deploy.logits(pkg,crop(data[:4],pkg))
    durations=[]
    for b in range(args.trials):
        xb=data[rng.choice(len(data),4,replace=False)]
        for idx in rng.permutation(len(models)):
            pkg=models[idx];sample=crop(xb,pkg)
            start=time.process_time_ns();wall=time.perf_counter_ns()
            z=deploy.logits(pkg,sample)
            elapsed=time.process_time_ns()-start;wall=time.perf_counter_ns()-wall
            assert np.isfinite(float(z[0,0,0]))
            durations.append(dict(trial=b,depth=pkg['depth'],method=pkg['method'],positions=z.shape[0]*z.shape[1],
                                  cpu_ms=elapsed/1e6,wall_ms=wall/1e6))
    summary=[]
    for pkg in models:
        key=pkg['depth'],pkg['method']
        rows=[r for r in durations if (r['depth'],r['method'])==key]
        item=dict(depth=key[0],method=key[1],trials=args.trials,positions=rows[0]['positions'])
        for m in ('cpu_ms','wall_ms'):
            item[m+'_p25'],item[m],item[m+'_p75']=np.percentile([r[m] for r in rows],[25,50,75])
        summary.append(item)
        print(item,flush=True)
    return durations,summary

def save(rows,name):
    with (args.out/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

if __name__=='__main__':
    assert not phase.SMOKE
    train,dev,tests=phase.corpora()
    del train,dev
    measurements=[];benchmark=[]
    for s in phase.SEEDS:
        for d,mode in CONFIGS:
            model=build(s,d,mode)
            row=check(model,tests)
            measurements.append(row)
            if s==173:benchmark.append(model)
    print('all checkpoints',len(measurements),'worst window error',
          max(r['direct_max_error'] for r in measurements),'crop',max(r['crop_max_error'] for r in measurements),flush=True)
    save(measurements,'checks.csv')
    trials,summary=timeit(benchmark,tests)
    save(trials,'timings.csv');save(summary,'throughput.csv')
