"""Recompute the primary crossover effects from stored held-out scores, without models or internet."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json

ROOT=Path('results/ring')
CROSS=ROOT/'cross'
SEEDS=(173,821,1901)
METHODS=('A1','B1','A8','B8')

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def crossover():
    records=read(CROSS/'runs.csv')
    contrasts=read(CROSS/'contrasts.csv')
    assert len(records)==24 and len(contrasts)==6
    groups=[];signs=[]
    assert {row['params'] for row in records}=={'137600'}
    assert all(float(row['equivariance'])==0 and float(row['own'])==0 and float(row['naive_difference'])>.1 for row in records)
    for step in (500,1000):
        by_seed=[]
        for seed in SEEDS:
            subset=[r for r in records if int(r['steps'])==step and int(r['seed'])==seed]
            assert len(subset)==4 and len({r['train_order_sha256'] for r in subset})==1
            by_mode=[]
            for name in METHODS:
                meta=next(r for r in subset if r['name']+r['d']==name)
                with np.load(CROSS/f'{name}_{seed}_{step}.npz') as raw:
                    doc=raw['docs']
                    y=raw['metrics'].astype(float)
                assert y.shape==(2560,2) and np.array_equal(np.bincount(doc),np.full(20,128))
                assert np.allclose(y.mean(0),[float(meta['bpb']),float(meta['accuracy'])],atol=2e-6)
                book=np.stack([y[doc==j].mean(0) for j in range(20)])
                book[:,1]*=100
                by_mode.append(book)
            by_seed.append(by_mode)
        data=np.array(by_seed)
        for tag,z in [(str(seed),data[j]) for j,seed in enumerate(SEEDS)]+[('mean',data.mean(0))]:
            for j,name in enumerate(METHODS):
                groups.append(dict(step=step,seed=tag,mode=name,books=20,positions=166400,acc=z[j,:,1].mean(),bpb=z[j,:,0].mean()))
            diffs=[z[0]-z[1],z[2]-z[3],z[0]-z[1]-z[2]+z[3]]
            for label,direction,diff in zip(('natural_A_minus_B','permuted_A_minus_B','interaction'),(1,-1,1),diffs):
                score=diff.mean(0)
                signacc=int(np.sum(direction*diff[:,1]>0));signbpb=int(np.sum(direction*diff[:,0]<0))
                signs.append(dict(step=step,seed=tag,contrast=label,acc_diff=score[1],bpb_diff=score[0],
                                  books_acc_expected_sign=signacc,books_bpb_expected_sign=signbpb))
                if tag=='mean':
                    row=next(r for r in contrasts if r['name']==label and int(r['step'])==step)
                    ix=np.random.default_rng(7461).integers(20,size=(20000,20))
                    lo,hi=np.percentile(diff[ix].mean(1),[2.5,97.5],axis=0)
                    assert np.allclose([score[0],lo[0],hi[0],score[1],lo[1],hi[1]],
                       [float(row[k]) for k in ('dbpb','bpb_lo','bpb_hi','dacc','acc_lo','acc_hi')],atol=2e-4)
    write(CROSS/'means.csv',groups)
    write(CROSS/'directions.csv',signs)
    print('crossover OK',len(records),'evaluated checkpoints, 166400 targets each')
    for s in signs:
        if s['step']==1000 and s['contrast']=='interaction':print(s)

def controls(split):
    path=ROOT/f'{split}_metrics.csv'
    if not path.is_file():return
    rows=read(path)
    for r in rows:
        mode=r['method'];seed=r['seed'];step=r['steps']
        if mode.startswith('ngram_'):
            with np.load(ROOT/f'count{seed}_{split}.npz') as f:
                met=f[mode[6:]];docs=f['docs']
        else:
            name=f"{mode}_{seed}_{step}_{split}"
            with np.load(ROOT/'scores'/(name+'.npz')) as f:
                met=f['metrics'];docs=f['docs']
            raw=json.loads((ROOT/'scores'/(name+'.json')).read_text())
            if not mode.startswith('compact'):
                assert all(x==0 and bad==0 for x,bad,_ in raw['check']['trials'])
                if mode=='binary':assert raw['check']['leak_test'][1]==64
            else:
                assert raw['bytes']<=550144
        assert met.shape==(int(r['positions'])//64,64,2)
        assert np.isfinite(met).all() and len(np.unique(docs))==20
        assert np.allclose(met.astype(float).mean((0,1)),[float(r['bpb'])*math.log(2),float(r['acc'])/100],atol=1e-6)
    print(split,'OK',len(rows),'model metrics')

if __name__=='__main__':
    crossover()
    controls('test');controls('test_320')
