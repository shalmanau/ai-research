"""Model-free audit of paired scope, length interactions and first-stage interventions."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,sys
OUT=Path('results/ring')
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/scale')
SEEDS=(173,821)
COLS=('acc','bpb','inner_acc','inner_bpb')

def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def write(rows,name):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def establish():
    runs=read(SOURCE/'scale_runs.csv');effects=read(SOURCE/'scale_contrasts.csv')
    assert len(runs)==68 and len(effects)==42,(len(runs),len(effects))
    assert {r['n_targets'] for r in runs}=={'768000'}
    assert {r['steps'] for r in runs}=={'1000'}
    assert {r['n'] for r in runs}=={'163840'}
    assert {r['ninner'] for r in runs}=={'112640'}
    assert {float(r['own_logit_delta']) for r in runs}=={0}
    assert {r['split'] for r in runs}=={'pg','news'}
    for d in (32,64,128):
        for L in range(4,9):
            count=set(int(r['params']) for r in runs if int(r['D'])==d and int(r['L'])==L)
            if count:assert count=={2*d*256+256+2*d+d*(2**L+1)+L*(4*d*d+5*d)},(d,L,count)
    for seed in SEEDS:
        assert len({r['targetsha'] for r in runs if int(r['seed'])==seed})==1
    data={};labels={}
    for r in runs:
        mode=r['order'];seed=int(r['seed']);D=int(r['D']);L=int(r['L']);split=r['split']
        file=SOURCE/(r['key']+'.npz')
        desc=json.loads(file.with_suffix('.json').read_text())
        assert not desc['smoke'] and int(desc['steps'])==1000
        assert int(r['N'])==2**L+1
        with np.load(file) as z:
            v=z[split].astype('float64')
            g=z[split+'_docs']
        assert np.isfinite(v).all() and v.shape==(640,4)
        assert np.allclose(v.mean(0),[float(r[k]) for k in COLS],atol=2e-6)
        if split in labels:
            assert np.array_equal(g,labels[split])
        labels[split]=g
        if split=='pg':
            assert np.array_equal(np.unique(g,return_counts=True)[1],np.full(20,32))
            v=np.stack([v[g==j].mean(0) for j in np.unique(g)])
        else:assert len(np.unique(g))==640
        v[:,[0,2]]*=100
        assert (split,D,L,seed,mode) not in data
        data[split,D,L,seed,mode]=v
    for split in labels:
        assert len({r['sha'] for r in runs if r['split']==split})==1
    for r in effects:
        def avg(field):
            return np.mean([data[r['split'],int(r['D']),int(r['L']),int(s),r[field]] for s in r['seeds'].split()],axis=0)
        diff=(avg('left')-avg('right')).mean(0)
        assert np.allclose(diff,[float(r['delta_'+k]) for k in COLS],atol=1e-8)
    print('verified',len(runs),'run-source records and',len(effects),'previously recorded paired contrasts')
    return data

def paired(data):
    allrows=[];detailed=[]
    for split in ('pg','news'):
        selected=[]
        def add(kind,L,D,seeds,x):
            selected.append((dict(split=split,contrast=kind,L=L,N=2**L+1 if L>0 else '',D=D,seeds=seeds,groups=len(x)),x))
        def get(order,L,D=64,seed=173):
            return data[split,D,L,seed,order]
        def gap(L,D=64,seed=173):
            return get('asc',L,D,seed)-get('desc',L,D,seed)
        series=[]
        for L in range(4,9):
            for seed in SEEDS:
                z=gap(L,64,seed)
                detailed.append(dict(split=split,L=L,D=64,seed=seed,acc=z[:,0].mean(),bpb=z[:,1].mean(),
                    n_acc_positive=int((z[:,0]>0).sum()),n_bpb_negative=int((z[:,1]<0).sum()),groups=len(z)))
            avg=np.mean([gap(L,64,s) for s in SEEDS],axis=0)
            series.append(avg)
            add('asc_minus_desc',L,64,'173 821',avg)
        add('L8_minus_L4',0,64,'173 821',series[-1]-series[0])
        add('mean_across_lengths',0,64,'173 821',np.mean(series,axis=0))
        add('linear_slope_per_level',0,64,'173 821',sum((i-2)*v for i,v in enumerate(series))/10)
        for D in (32,64,128):
            for L in (4,8):add('width_control',L,D,'173',gap(L,D))
        for L in (4,8):add('D128_minus_D32',L,0,'173',gap(L,128)-gap(L,32))
        components=[]
        for L in (4,6,8):
            a=get('asc',L);b=get('desc',L);c=get('early',L);d=get('late',L)
            first=(a-d+c-b)/2
            others=(a-c+d-b)/2
            interact=(a-d)-(c-b)
            assert np.allclose(first+others,a-b,atol=1e-10)
            components.append([first,others,interact])
            for name,z in zip(('first_bit','other_bits','factor_interaction'),components[-1]):add(name,L,64,'173',z)
        for name,z in zip(('first_bit','other_bits','factor_interaction'),np.mean(components,axis=0)):add(name,0,64,'173',z)
        # One common draw of cluster multiplicities for all lengths, conditions and seeds.
        n=len(selected[0][1])
        rng=np.random.default_rng(815601)
        W=rng.multinomial(n,np.full(n,1/n),size=20000).astype(float)/n
        stacked=np.concatenate([x for m,x in selected],axis=1)
        draws=(W@stacked).reshape(len(W),len(selected),4)
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
        for j,(row,x) in enumerate(selected):
            for i,k in enumerate(COLS):
                row[k]=x[:,i].mean();row[k+'_lo']=lo[j,i];row[k+'_hi']=hi[j,i]
            allrows.append(row)
            if row['L']==0 or row['contrast']=='asc_minus_desc':
                print(split,row['contrast'],row['N'],round(row['acc'],3),'[',round(row['acc_lo'],3),round(row['acc_hi'],3),']',round(row['bpb'],5))
    write(allrows,'scale_effects.csv');write(detailed,'scale_signs.csv')

if __name__=='__main__':paired(establish())
