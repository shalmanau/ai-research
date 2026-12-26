"""Recompute geometry, selected orientation and independent held-out predictions of internal.py."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
from spatial import OUT,symmetries
from arrange import make_address,programs
from photo import index
SMOKE='--smoke' in sys.argv
SOURCE=Path('cache/classify-smoke') if SMOKE else OUT
MODELS=SOURCE if SMOKE else Path('../data/classify')
SEEDS=(173,) if SMOKE else (173,821)
CUTS=(4,8)
BUDGET=(1,4,16)
METRICS=('accuracy','agreement','nll','exact','geometry')
def save(rows,file):
    with (SOURCE/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def unpack(cut,k,seed):
    with np.load(SOURCE/f'internal-{seed}-{cut}-{k}.npz') as raw:
        z={key:raw[key] for key in raw.files}
    model=MODELS/f'tree-cifar-{seed}'
    assert z['model_hash'].item()==hashlib.sha256(model.with_suffix('.pt').read_bytes()).hexdigest()
    rows=z['rows'];n=len(rows);ii=np.arange(n)
    assert rows.shape==((5 if SMOKE else 588),17)
    assert np.unique(rows).size==17*n
    with np.load(OUT/'spatial-cifar-pixel.npz') as prev:assert np.array_equal(prev['rows'][:n],rows)
    labels=z['labels'];ref=z['original']
    if not SMOKE:
        with np.load(model.with_suffix('.npz')) as file:
            assert np.array_equal(labels,file['labels'][rows[:,16]])
            bad=ref.argmax(1)!=file['pred_cnn'][rows[:,16]]
            if bad.any():
                p=np.sort(ref[bad],1)
                assert np.max(p[:,-1]-p[:,-2])<1.e-4
    L=6 if cut==4 else 4
    rng=np.random.default_rng(78091+cut)
    permutations=np.stack([rng.permutation(L) for _ in range(n)])
    sign=rng.integers(2,size=(n,L))
    assert np.array_equal(permutations,z['permutations']) and np.array_equal(sign,z['signs'])
    observed=np.stack([index(a,s) for a,s in zip(permutations,sign)])
    d4=symmetries(L//2)
    methods=z['methods'].tolist();book=z['routes'].astype(int);answers=z['answers'];alt=z['alternatives']
    assert answers.shape==(n,len(methods),10) and book.shape==(n,len(methods),1<<L)
    assert np.array_equal(make_address(*programs(book)),book)
    assert np.array_equal(np.sort(book,-1),np.broadcast_to(np.arange(1<<L),book.shape))
    base=book[:,methods.index('dp')]
    for j,key in enumerate(methods):
        if not key.startswith('dp-'):continue
        order=base[:,d4]
        assert np.any(np.all(book[:,j,None]==order,2),1).all()
        if 'score_'+key[3:] in z:
            score=z['score_'+key[3:]]
            assert np.all(np.isfinite(score))
            choice=score.argmin(1)
            assert np.array_equal(book[:,j],order[ii,choice])
            assert np.allclose(answers[:,j],alt[ii,choice],atol=2.e-5)
    for p in (ref,answers,alt):
        assert np.all(np.isfinite(p)) and np.all(p>=0.) and np.allclose(p.sum(-1),1.,atol=2.e-6)
    actual=np.take_along_axis(observed[:,None],book,axis=2)
    exact=np.all(actual==np.arange(1<<L),2)
    success=np.any(np.all(actual[:,:,None]==d4[None,None],3),2)
    assert np.all(success>=exact)
    if np.any(exact):
        orig=np.broadcast_to(ref[:,None],answers.shape)
        assert np.max(abs(answers[exact]-orig[exact]))<2.e-5
    probs=np.concatenate([answers,ref[:,None],alt.mean(1,keepdims=True)],1).astype(float)
    names=methods+['original','dp-ensemble']
    # The ensemble is a distribution over orientations, hence no particular choice of coordinates.
    geom=np.stack([exact,success],-1).astype(float)
    geom=np.concatenate([geom,np.ones((n,1,2)),np.full((n,1,2),np.nan)],1)
    pred=probs.argmax(2)
    nll=-np.log(probs[ii,:,labels].clip(min=1.e-30))
    vals=np.concatenate([np.stack([100.*(pred==labels[:,None]),100.*(pred==ref.argmax(1)[:,None]),nll],-1),geom*100.],2)
    costs=[]
    for phase in ('time','setup'):
        for op,ms in zip(z[phase+'_names'].tolist(),z['cpu_ms' if phase=='time' else 'setup_ms']):
            div=n if phase=='time' else 1
            if op.startswith('batch-'):div*=len(methods)
            costs.append(dict(seed=seed,cut=cut,examples=k,phase=phase,operation=op,total_ms=float(ms),per_call_ms=ms/div))
    return names,vals,costs,ref,labels,rows

def run():
    rng=np.random.default_rng(88510)
    outputs=[];effects=[];costs=[];reference={}
    for cut in CUTS:
        for k in BUDGET:
            trials=[]
            for seed in SEEDS:
                methods,x,t,ref,labels,rows=unpack(cut,k,seed)
                n=len(rows)
                if seed in reference:
                    a,b,c=reference[seed]
                    assert np.allclose(a,ref,atol=2.e-5) and np.array_equal(b,labels) and np.array_equal(c,rows)
                else:reference[seed]=(ref,labels,rows)
                if trials:assert methods==names
                names=methods
                trials.append(x);costs.extend(t)
            raw=np.stack(trials);x=raw.mean(0)
            flat=x.reshape(n,-1)
            total=100 if SMOKE else 10000
            draws=[]
            for offset in range(0,total,500):
                W=rng.multinomial(n,np.full(n,1/n),size=min(total-offset,500))/n
                draws.append((W@flat).reshape(len(W),len(names),len(METRICS)))
            draws=np.concatenate(draws)
            def stats(i,j=None):
                out={'cut':cut,'examples':k,'groups':n}
                if j is not None:out.update(left=names[i],right=names[j])
                else:out.update(method=names[i])
                def select(q):return q[:,i]-q[:,j] if j is not None else q[:,i]
                vals=select(x).mean(0);lo,hi=np.percentile(select(draws),[2.5,97.5],axis=0)
                for key,m,l,h in zip(METRICS,vals,lo,hi):
                    out[key]=m;out[key+'_lo']=l;out[key+'_hi']=h
                for a,seed in enumerate(SEEDS):
                    vals=select(raw[a]).mean(0)
                    for key,v in zip(METRICS,vals):out[f'{key}_{seed}']=v
                return out
            for i,key in enumerate(names):
                row=stats(i);outputs.append(row)
                if key in ('unadjusted','original','dp','dp-next','dp-all','dp-entropy','dp-info','dp-ensemble',
                           'white','pink','pink-std','real','dp-pink','dp-real'):
                    print(cut,k,key,*(round(row[k],2) for k in ('accuracy','agreement','exact','geometry')))
                for j,baseline in enumerate(names):
                    if baseline==key or baseline not in ('unadjusted','original','dp','dp-next','dp-entropy','dp-info','white','pink','real','dp-real'):continue
                    effects.append(stats(i,j))
    print('verified',len(outputs),'averages and',len(effects),'contrasts')
    save(outputs,'internal_means.csv');save(effects,'internal_effects.csv');save(costs,'internal_cost.csv')
if __name__=='__main__':run()
