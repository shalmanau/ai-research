"""Model-free fold diagnostics and paired held-out intervals."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,sys
OUT=Path('results/ring')
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'fold'
SEEDS=(173,821,1901)
FIELDS=('acc','bpb','match','kl','prefix_mse')
CASES=(('tied',4),('tied',3),('tied',5),('wide',4),('multidepth',4))

def store(rows,file):
    with (OUT/file).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def establish():
    records={};metadata={};reference=window=0.
    for mode,d in CASES:
        tables={}
        for seed in SEEDS:
            path=SOURCE/f'fold-{mode}-s{seed}-d{d}.json'
            desc=json.loads(path.read_text())
            assert not desc['smoke'] and tuple(desc['fields'])==FIELDS and desc['argmax']=='logits'
            assert desc['seed']==seed and desc['mode']==mode and desc['depth']==d
            assert desc['dev_n']==81920 and desc['worst']<1e-4 and desc['reference_error']<1e-4
            window=max(window,desc['worst']);reference=max(reference,desc['reference_error'])
            for k in ('dev_sha','evalsha'):
                if k in metadata:assert metadata[k]==desc[k]
                metadata[k]=desc[k]
            with np.load(path.with_suffix('.npz')) as file:
                assert len(file.files)==2+2*len(desc['methods'])
                for split in ('pg','wiki'):
                    doc=file[split+'_docs']
                    groups=np.unique(doc)
                    counts=np.unique(doc,return_counts=True)[1]
                    assert len(groups)==(20 if split=='pg' else 320) and len(set(counts))==1
                    if split in metadata:assert np.array_equal(doc,metadata[split])
                    metadata[split]=doc
                    for method in desc['methods']:
                        x=file[split+'_'+method].astype(float)
                        assert x.shape==(320,5) and np.isfinite(x).all()
                        assert np.all(x>=-1e-5) and np.all(x[:,[0,2]]<=1)
                        if method=='teacher':assert np.allclose(x[:,2:],[1.,0.,0.])
                        if split=='pg':x=np.stack([x[doc==j].mean(0) for j in groups])
                        x[:,[0,2]]*=100
                        tables.setdefault((split,method),[]).append(x)
        for (split,method),parts in tables.items():
            assert len(parts)==len(SEEDS)
            records[mode,d,split,method]=np.stack(parts)
    print('verified',len(records)*len(SEEDS),'results, max standalone error',window,'max prior error',reference)
    return records

def summarize(data):
    measures=[];effects=[];rng=np.random.default_rng(5996)
    for (mode,depth,split,method),x in data.items():
        row=dict(mode=mode,depth=depth,split=split,method=method)
        for j,k in enumerate(FIELDS):
            row[k]=x[:,:,j].mean()
        for s,v in zip(SEEDS,x[:,:,0].mean(1)):row[f'acc_{s}']=v
        measures.append(row)
    for mode,depth in CASES:
        for split in ('pg','wiki'):
            items={k[-1]:v for k,v in data.items() if k[:3]==(mode,depth,split)}
            pairs=[]
            for name in items:
                if name!='raw':pairs.append((name,'raw'))
                if name not in ('raw','teacher'):pairs.append((name,'teacher'))
                if name not in ('raw','teacher','fold'):pairs.append(('fold',name))
            for a,b in (('bias','readout'),('bias','local'),('bias','scalar'),('bias','channel'),('side','pair'),('joint','side')):
                if a in items and b in items:pairs.append((a,b))
            deltas=np.stack([items[a]-items[b] for a,b in pairs],axis=1)
            ng=deltas.shape[2]
            w=rng.multinomial(ng,np.full(ng,1/ng),size=10000)/ng
            draws=(w@deltas.mean(0).transpose(1,0,2).reshape(ng,-1)).reshape(10000,len(pairs),-1)
            low,high=np.percentile(draws,[2.5,97.5],axis=0)
            for i,(a,b) in enumerate(pairs):
                row=dict(mode=mode,depth=depth,split=split,left=a,right=b)
                for j,k in enumerate(FIELDS):
                    row[k]=deltas[:,i,:,j].mean();row[k+'_lo']=low[i,j];row[k+'_hi']=high[i,j]
                for s,v in zip(SEEDS,deltas[:,i,:,0].mean(1)):row[f'acc_{s}']=v
                if a in ('bias','fold') and b in ('raw','teacher','bias'):
                    print(mode,depth,split,a,b,*(round(row[k],3) for k in ('acc','acc_lo','acc_hi','bpb')))
                effects.append(row)
    store(measures,'fold_means.csv');store(effects,'fold_effects.csv')

if __name__=='__main__':summarize(establish())
