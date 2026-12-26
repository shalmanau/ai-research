"""Independent, model-free verification of depth comparisons and their held-out uncertainty."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,sys
OUT=Path('results/ring')
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/loop')
SEEDS=(173,821,1901)
MODES=('tied','wide','small','multidepth')
HEADS=('r8','r16','r32','r64','r128','r8_d6','r16_d6','r32_d7','r32_d8')
FIELDS=('acc','bpb','changed','helped','hurt','tv','margin','prefix','fusion','scale','invsd')
def read(path):
    with path.open() as f:return list(csv.DictReader(f))

def store(rows,file):
    with (OUT/file).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)

def establish():
    rows=read(SOURCE/'loop_runs.csv');means=read(SOURCE/'loop_means.csv');effects=read(SOURCE/'loop_contrasts.csv')
    assert len(rows)==216 and len(means)==72 and len(effects)==126
    assert {int(r['steps']) for r in rows}=={1000}
    assert {int(r['targets']) for r in rows}=={780000}
    assert {int(r['positions']) for r in rows}=={81920}
    assert max(float(r['window_delta']) for r in rows)<1e-4
    assert max(float(r['margin_error']) for r in rows)<1e-4
    for s in SEEDS:assert len({r['targetsha'] for r in rows if int(r['seed'])==s})==1
    for split in ('pg','wiki'):assert len({r['sha'] for r in rows if r['split']==split})==1
    meta={};grouped={};refs={}
    for mode in MODES:
        for seed in SEEDS:
            path=SOURCE/f'loop-{mode}-s{seed}.json'
            desc=json.loads(path.read_text())
            assert not desc['smoke'] and tuple(desc['heads'])==HEADS and tuple(desc['fields'])==FIELDS
            assert desc['params']=={'tied':49856,'wide':133376,'small':50068,'multidepth':49856}[mode]
            with np.load(path.with_suffix('.npz')) as file:
                for split in ('pg','wiki'):
                    x=file[split].astype(float)
                    doc=file[split+'_docs']
                    assert x.shape==(320,9,11) and np.isfinite(x).all()
                    if split in refs:assert np.array_equal(doc,refs[split])
                    refs[split]=doc
                    assert np.allclose(x[:,:,0]-x[:,2:3,0],x[:,:,3]-x[:,:,4],atol=1e-7)
                    assert np.all(x[:,:,2]+1e-8>=x[:,:,3]+x[:,:,4])
                    assert np.allclose(x[:,:,6],x[:,:,7:10].sum(2),atol=1e-5)
                    assert np.allclose(x[:,2,2:10],0,atol=1e-5)
                    if split=='pg':
                        assert np.array_equal(np.unique(doc,return_counts=True)[1],np.full(20,16))
                        x=np.stack([x[doc==j].mean(0) for j in np.unique(doc)])
                    else:assert len(np.unique(doc))==320
                    x[:,:,[0,2,3,4]]*=100
                    for j,head in enumerate(HEADS):
                        meta[mode,seed,split,head]=x[:,j]
    for r in rows:
        x=meta[r['mode'],int(r['seed']),r['split'],r['head']].mean(0)
        assert np.allclose(x,[float(r[k]) for k in FIELDS],atol=1e-6)
    for r in means:
        k=r['mode'],r['split'],r['head']
        x=grouped[k]=np.stack([meta[k[0],s,k[1],k[2]] for s in SEEDS]).mean(0)
        assert np.allclose(x.mean(0),[float(r[k]) for k in FIELDS],atol=1e-6)
    for r in effects:
        x=grouped[r['left'],r['split'],r['name1']]-grouped[r['right'],r['split'],r['name2']]
        assert np.allclose(x.mean(0)[:2],[float(r[k]) for k in ('dacc','dbpb')],atol=1e-6)
    print('verified 216 metrics, 72 means, 126 contrasts')
    print('worst standalone window difference',max(float(r['window_delta']) for r in rows))
    print('worst per-token margin residual',max(float(r['margin_error']) for r in rows))
    return grouped

def bootstrap(grouped):
    out=[]
    for split in ('pg','wiki'):
        cases=[]
        for m in MODES:
            def pair(name,a,b,other=None):
                n=other or m
                u=grouped[m,split,a];v=grouped[n,split,b]
                cases.append((dict(split=split,mode=m,effect=name,left=a,right=b,other=n,clusters=len(u)),u-v))
            pair('shorter_r8','r8','r32')
            pair('longer_r128','r128','r32')
            pair('depth_at_r8','r8_d6','r8')
            pair('less_context_at_d6','r8_d6','r32')
            pair('depth_at_r32','r32_d8','r32')
            pair('more_context_at_d8','r128','r32_d8')
            pair('more_context_at_d7','r64','r32_d7')
        for head in ('r8','r32','r128'):
            for other in ('wide','small','multidepth'):
                u=grouped['tied',split,head];v=grouped[other,split,head]
                cases.append((dict(split=split,mode='tied',effect='tied_minus_'+other,left=head,right=head,other=other,clusters=len(u)),u-v))
        for alt in ('wide','small','multidepth'):
            u=grouped['tied',split,'r128']-grouped['tied',split,'r32']
            v=grouped[alt,split,'r128']-grouped[alt,split,'r32']
            cases.append((dict(split=split,mode='tied',effect='adaptation_interaction',left='r128',right='r32',other=alt,clusters=len(u)),u-v))
        rng=np.random.default_rng(12869)
        n=len(cases[0][1])
        W=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        stacked=np.concatenate([x[:,:2] for r,x in cases],axis=1)
        draws=(W@stacked).reshape(len(W),len(cases),2)
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
        for j,(r,x) in enumerate(cases):
            for i,k in enumerate(('acc','bpb')):
                r[k]=x[:,i].mean();r[k+'_lo']=lo[j,i];r[k+'_hi']=hi[j,i]
            out.append(r)
            if r['mode']=='tied' and r['effect'] in ('depth_at_r8','less_context_at_d6','depth_at_r32','more_context_at_d8','longer_r128'):
                print(split,r['effect'],round(r['acc'],3),round(r['acc_lo'],3),round(r['acc_hi'],3))
    store(out,'loop_effects.csv')

if __name__=='__main__':bootstrap(establish())
