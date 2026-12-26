"""Cross-check training and test positions before comparing the two independent scripts."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,sys
OUT=Path('results/ring')
PHASE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/phase')
FOLD=Path(sys.argv[2]) if len(sys.argv)>2 else OUT/'fold'
OFFSET=Path(sys.argv[3]) if len(sys.argv)>3 else OUT/'offset'
SEEDS=(173,821,1901)
NATIVE={
  'teacher':'old6-1000_{}_orig',
  'local':'old6-1000_{}_z33',
  'raw':'old6-1000_{}_r8',
  'readout':'old6-1000_{}_r8_affine',
  'probe':'old6-1000_{}_r8_probe',
  'tied4_1000':'tied4-1000_{}_r8',
  'tied4_1400':'tied4-1400_{}_r8',
  'tied4_1800':'tied4-1800_{}_r8',
  'untied4_1000':'untied4-1000_{}_r8',
  'tied6_1000':'tied6-1000_{}_z33',
  'late6_1000':'late6-1000_{}_z44',
}
METHODS=('bias','fold','fold4096','fold256','side','pair','joint','scalar','channel','fusion')
def load_results(s,split):
    phase=PHASE/f'phase-s{s}.json'
    fold=FOLD/f'fold-tied-s{s}-d4.json'
    offset=OFFSET/f'offset-tied-s{s}.json'
    meta=[json.loads(path.read_text()) for path in (phase,fold,offset)]
    assert not any(row['smoke'] for row in meta)
    assert len({row['dev_sha'] for row in meta})==1
    assert len({row['evalsha'][split] for row in meta})==1
    with np.load(phase.with_suffix('.npz')) as file:pg=dict(file)
    with np.load(fold.with_suffix('.npz')) as file:fg=dict(file)
    with np.load(offset.with_suffix('.npz')) as file:og=dict(file)
    docs=pg[split+'_docs']
    for z in (fg,og):assert np.array_equal(docs,z[split+'_docs'])
    methods={name:pg[key.format(split)][:,:2] for name,key in NATIVE.items()}
    for name in METHODS:methods[name]=fg[f'{split}_{name}'][:,:2]
    for name in ('iid_ascii','iid_bytes','const_ascii','nonlinear_only','residual_only'):
        methods[name]=og[f'{split}_d4_{name}']
    checks={}
    for name in ('raw','teacher','local','readout'):
        checks[name]=fg[f'{split}_{name}'][:,:2]-methods[name]
    checks['offset']=og[f'{split}_d4_mean']-methods['bias']
    ids=np.unique(docs)
    cluster=lambda x:np.stack([x[docs==j].astype(float).mean(0) for j in ids])*np.array([100,1])
    return {name:cluster(arr) for name,arr in methods.items()},checks

def save(rows,name):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def main():
    rows=[];audits=[]
    for split in ('pg','wiki'):
        cases=[]
        for s in SEEDS:
            z,checks=load_results(s,split)
            cases.append(z)
            for name,a in checks.items():
                dacc=np.abs(a[:,0]).sum()*256
                loss_error=np.abs(a[:,1]).max()
                audits.append(dict(split=split,seed=s,comparison=name,window_accuracy_diff_total=dacc,max_bpb_error=loss_error))
        n=len(cases[0]['teacher'])
        rng=np.random.default_rng(59138)
        w=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        labels=[];deltas=[]
        for adapted in ('bias','fold','fold4096','fold256','side','pair','joint','scalar','channel','fusion','iid_ascii','iid_bytes'):
            for reference in NATIVE:
                if adapted not in ('bias','fold','fold4096') and reference not in ('teacher','tied4_1000','raw'):continue
                deltas.append(np.stack([z[adapted]-z[reference] for z in cases]))
                labels.append((adapted,reference))
        draws=(w@np.concatenate([x.mean(0) for x in deltas],1)).reshape(10000,len(deltas),2)
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
        for j,((left,right),x) in enumerate(zip(labels,deltas)):
            rec=dict(split=split,left=left,right=right,groups=n)
            for i,k in enumerate(('acc','bpb')):
                rec[k]=x[:,:,i].mean();rec[k+'_lo']=lo[j,i];rec[k+'_hi']=hi[j,i]
                for s,v in zip(SEEDS,x[:,:,i].mean(1)):rec[f'{k}_{s}']=v
            rows.append(rec)
            if left in ('bias','fold') and right in ('teacher','tied4_1000','tied4_1400','untied4_1000'):
                print(split,left,right,*(round(rec[k],4) for k in ('acc','acc_lo','acc_hi','bpb')))
    save(audits,'phase_crosscheck.csv')
    print('maximum window hit difference summed by split and seed',max(r['window_accuracy_diff_total'] for r in audits),
          'max per-window bit difference',max(r['max_bpb_error'] for r in audits))
    save(rows,'phase_compression.csv')

if __name__=='__main__':main()
