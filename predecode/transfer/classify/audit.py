"""Recompute accuracies from per-example predictions. No weights or input files needed."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,argparse,hashlib
parser=argparse.ArgumentParser()
parser.add_argument('source',type=Path,nargs='?',default=None)
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--tasks',default='fashion,cifar,svhn,speech')
parser.add_argument('--out',type=Path)
args=parser.parse_args()
SMOKE=args.smoke
SOURCE=args.source or (Path('cache/classify-smoke') if SMOKE else Path('../data/classify'))
OUT=args.out or (SOURCE if SMOKE else Path('results/classify'))
OUT.mkdir(exist_ok=True,parents=True)
TASKS=args.tasks.split(',')
SEEDS=(173,) if SMOKE else (173,821)
DRAWS=2 if SMOKE else 16
SIZES=(1,4,16,64,128)
B=200 if SMOKE else 10000
COUNTS={'fashion':(57952,2048,10000,10000),'cifar':(47952,2048,10000,10000),
        'svhn':(71209,2048,26032,26032),'speech':(5384,793,1823,384)}
def read(name,method):
    with (SOURCE/name).open() as f:
        rows=[r for r in csv.DictReader(f) if r['task'] in TASKS]
    out={(r['task'],int(r['seed']),r[method]):r for r in rows}
    assert len(out)==len(rows)
    return out

def save(rows,name):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def hasharray(x):return hashlib.sha256(x.tobytes()).hexdigest()

def validate_layout(info):
    anchor=info['shared'];task=info['task']
    nbits=6 if task=='speech' else 8
    cues=anchor['cues'];assert len(set(cues))==nbits
    hidden=np.random.default_rng(21447).permutation(nbits)
    assert np.array_equal(anchor['hidden'],hidden)
    ascending=list(range(nbits))
    order=np.argsort(cues,kind='stable').tolist()
    assert order==anchor['order']==hidden[anchor['measured_hidden_order']].tolist()
    ref=dict(mse=order,asc=ascending,desc=ascending[::-1],random=np.random.default_rng(6754).permutation(nbits).tolist())
    if nbits==8:ref['morton']=[0,4,1,5,2,6,3,7]
    for key in list(ref):
        if key!='random':ref['hidden_'+key]=order if key=='mse' else hidden[ref[key]].tolist()
    assert ref==anchor['controls']
    if task in ('speech','cifar'):ref['cnn']=None
    iselect=np.random.default_rng(1147).permutation(info['ntrain'])[:4096]
    assert len(iselect)==anchor['anchor_size'] and hasharray(iselect)==anchor['anchor_index_sha']
    recovery=anchor['recovery']
    expected={f'{m}_{k}' for m in ('mse','profile') for k in SIZES}|{'uncorrected','oracle'}
    assert set(recovery)==expected
    assert recovery['oracle']==[order]*DRAWS and recovery['uncorrected']==[hidden[order].tolist()]*DRAWS
    for v in recovery.values():assert len(v)==DRAWS and all(sorted(p)==ascending for p in v)
    if not SMOKE:
        location=Path('results/classify')/(task+'_energy.npz')
        if location.is_file():
            with np.load(location) as stored:
                assert np.allclose(stored['bit_mse'],cues,rtol=5e-5,atol=2e-6)
    return ref

def verify(task,runs,transfer):
    fits=0;worst=0.;ng=0;root={};profiles={};metadata=[];seeded=[]
    for seed in SEEDS:
        file=SOURCE/f'tree-{task}-{seed}.json'
        row=json.loads(file.read_text())
        assert row['task']==task and row['seed']==seed and bool(row['smoke'])==SMOKE and row['draw_count']==DRAWS
        info=row['experiments'];aliases=row['aliases']
        assert len({v['examples_sha'] for v in info.values()})==1
        assert len({v['params'] for k,v in info.items() if k!='cnn'})==1
        if root:assert root==row['shared']
        root=row['shared']
        ctrl=validate_layout(row)
        assert not set(info)&set(aliases) and set(info)|set(aliases)==set(ctrl)
        assert all(ctrl[alias]==ctrl[original] for alias,original in aliases.items())
        assert len({str(ctrl[k]) for k in info})==len(info)
        fits+=len(info)
        with np.load(file.with_suffix('.npz')) as filedata:z=dict(filedata)
        labels=z['labels'];groups=z['groups'];ng=len(np.unique(groups))
        assert hasharray(labels.astype(np.int64))==root['test_target_sha']
        if metadata:
            assert np.array_equal(labels,metadata[0]) and np.array_equal(groups,metadata[1])
        metadata=[labels,groups]
        assert len(labels)==len(groups)==row['ntest'] and (labels>=0).all()
        shape=tuple(row[k] for k in ('ntrain','ncal','ntest'))
        if SMOKE:assert shape==(512,128,128)
        else:assert (*shape,ng)==COUNTS[task]
        assert len(z)==2+len(ctrl)+len(root['recovery'])
        observed={};hits={}
        for name,expected in ctrl.items():
            actual=aliases.get(name,name);rec=info[actual];pred=z['pred_'+name]
            assert expected==rec['effective_order']
            assert pred.shape==labels.shape and np.array_equal(pred,z['pred_'+actual])
            assert rec['train_n']==row['ntrain'] and rec['steps']==rec['epochs']*math.ceil(row['ntrain']/192)
            assert rec['epochs']==(1 if SMOKE else (26 if task=='speech' else 10))
            if expected is not None:
                assert rec['max_direct_difference']<1e-4
                worst=max(worst,rec['max_direct_difference'])
            acc=np.mean(pred==labels)
            item=runs.pop((task,seed,name))
            assert item['trained_as']==actual and item['examples_sha']==rec['examples_sha']
            assert abs(float(item['accuracy'])-100*acc)<1e-7 and abs(rec['accuracy']-acc)<1e-9
            assert int(item['steps'])==rec['steps'] and int(item['params'])==rec['params']
            hits[name]=(pred==labels)[None]
        assert np.array_equal(z['pred_hidden_mse'],z['pred_mse'])
        for name,routes in root['recovery'].items():
            pred=z['cal_'+name]
            assert pred.shape==(DRAWS,len(labels))
            hit=pred==labels[None]
            scores=hit.mean(1)
            exact=np.mean([v==root['order'] for v in routes])
            item=transfer.pop((task,seed,name))
            ref=np.array([exact,scores.mean(),scores.std()])*100
            assert np.allclose(ref,[float(item[k]) for k in ('order_recovered','accuracy','draw_sd')],rtol=0,atol=1e-7)
            for x,route in zip(pred,routes):
                r=tuple(route)
                if r in observed:assert np.array_equal(x,observed[r])
                else:observed[r]=x
            hits['cal_'+name]=hit
        assert np.array_equal(observed[tuple(root['order'])],z['pred_mse'])
        assert len(observed)==row['unique_inference_orders']
        seeded.append(hits)
    print(task, 'verified',fits,'trainings',len(ctrl),'reported modes',len(labels),'examples',ng,'groups',
          'max explicit error',worst,'order',root['order'],flush=True)
    bymode={k:np.stack([v[k] for v in seeded]).astype(float)*100 for k in seeded[0]}
    return bymode,groups,root,info,aliases

def ci(data,groups,rng):
    # A two-column cluster statistic suffices for micro-accuracy. Collapsing identical
    # (sum, n) values and multinomial resampling gives the exact cluster bootstrap law.
    _,g=np.unique(groups,return_inverse=True)
    n=len(g);count=np.bincount(g)
    total=np.bincount(g,weights=data)
    units=len(count)
    assert len(data)==n and np.isclose(total.sum()/n,data.mean())
    pair=np.stack((total,count),axis=1)
    kinds,frequency=np.unique(pair,axis=0,return_counts=True)
    w=rng.multinomial(units,frequency/units,size=B)
    vals=w@kinds
    score=vals[:,0]/vals[:,1]
    return np.percentile(score,(2.5,97.5))

def measure(values,groups,rng):
    # First average paired training seeds and calibration draws at the individual example.
    by_case=values.mean((0,1))
    by_draw=values.mean((0,2));by_seed=values.mean((1,2))
    lo,hi=ci(by_case,groups,rng)
    repetitions=len(by_draw)
    if repetitions>1:
        chosen=rng.integers(repetitions,size=(B,repetitions))
        draw_lo,draw_hi=np.percentile(by_draw[chosen].mean(1),(2.5,97.5))
    else:draw_lo=draw_hi=''
    return dict(mean=by_case.mean(),lo=lo,hi=hi,draw_sd=by_draw.std(),draw_lo=draw_lo,draw_hi=draw_hi,
                **{f'seed_{s}':v for s,v in zip(SEEDS,by_seed)})

def summarize(task,packed):
    hits,groups,root,experiments,aliases=packed
    measures=[];cases=[]
    rng=np.random.default_rng(4365+list(COUNTS).index(task))
    common=dict(task=task,n=len(groups),groups=len(np.unique(groups)),seeds=len(SEEDS))
    for k,vals in hits.items():
        calibrated=k.startswith('cal_')
        actual='mse' if calibrated else aliases.get(k,k)
        name=k[4:] if calibrated else k
        exact=100*np.mean([v==root['order'] for v in root['recovery'][name]]) if calibrated else ''
        rec=experiments[actual]
        measures.append(dict(**common,mode=k,trained_as=actual,params=rec['params'],
                             steps=rec['steps'],order_exact_pct=exact,**measure(vals,groups,rng)))
    def diff(a,b):
        values=hits[a]-hits[b]
        cases.append(dict(**common,left=a,right=b,**measure(values,groups,rng)))
    for k in ('asc','desc','random','morton','cnn'):
        if k in hits:diff('mse',k)
        if 'hidden_'+k in hits:diff('hidden_mse','hidden_'+k)
    diff('cal_oracle','cal_uncorrected')
    for s in SIZES:
        for detector in ('mse','profile'):
            a=f'cal_{detector}_{s}'
            diff(a,'cal_uncorrected');diff(a,'cal_oracle')
        diff(f'cal_profile_{s}',f'cal_mse_{s}')
    for row in cases:
        if row['left']=='mse' or (row['left'] in ('cal_profile_128','cal_mse_128') and row['right']=='cal_oracle'):
            print(' ',row['left'],'minus',row['right'],*(round(row[k],3) for k in ('mean','lo','hi')),flush=True)
    return measures,cases

if __name__=='__main__':
    runs=read('classify_runs.csv','mode')
    transfer=read('classify_transfer.csv','setting')
    measures=[];cases=[]
    for task in TASKS:
        parts=verify(task,runs,transfer)
        a,b=summarize(task,parts)
        measures.extend(a);cases.extend(b)
    assert not runs and not transfer
    save(measures,'classify_means.csv');save(cases,'classify_effects.csv')
    print('verified means',len(measures),'paired contrasts',len(cases),flush=True)
