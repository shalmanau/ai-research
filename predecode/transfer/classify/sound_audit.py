"""Frozen command classification and paired clustered uncertainty by disjoint speaker groups."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
import sys,csv,hashlib
SMOKE='--smoke' in sys.argv
BASE=Path('cache/classify-smoke') if SMOKE else Path('results/classify')
MODELS=Path('../data/classify')
SEEDS=(173,821)
CUTS=(4,8)
BUDGET=(1,4,16)
METRICS=('accuracy','agreement','nll','kl','exact','order','bits_signed')
def save(rows,file):
    with (BASE/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def read(seed,cut):
    with np.load(BASE/f'sound-{seed}-{cut}.npz') as raw:z={k:raw[k] for k in raw.files}
    model=MODELS/f'tree-speech-{seed}.pt'
    assert z['model_hash'].item()==hashlib.sha256(model.read_bytes()).hexdigest()
    a=z['answers'].astype(float);p=z['original'].astype(float);y=z['labels'];methods=z['methods'].tolist()
    groups=z['groups'];cal=z['calibration_speakers'];test=z['test_speakers'];rows=z['rows']
    assert len(cal)==793 and len(test)==(12 if SMOKE else 1823)
    assert not set(cal)&set(test) and len(np.unique(rows))==rows.size
    g=len(rows);n=len(y);M=len(methods);L=5 if cut==4 else 4
    assert a.shape==(n,3,M,8) and p.shape==(n,8) and len(np.unique(groups))==g
    assert rows.shape==(g,16)
    if not SMOKE:
        assert len(np.unique(test))==384
        for sp in np.unique(test):assert len(np.unique(groups[test==sp]))==1
        for sp in np.unique(cal):assert np.any(cal[rows]==sp,1).sum()<=1
        rng=np.random.default_rng(198179);split=[];pending=[]
        for talk in rng.permutation(np.unique(cal)):
            pending.extend(np.flatnonzero(cal==talk).tolist())
            if len(pending)>=16:split.append(rng.permutation(pending)[:16]);pending=[]
        assert np.array_equal(rows,np.stack(split))
        for i,chunk in enumerate(np.array_split(rng.permutation(np.unique(test)),len(rows))):
            assert (groups[np.isin(test,chunk)]==i).all()
    for q in (p,a):
        assert np.isfinite(q).all() and (q>=0).all() and np.allclose(q.sum(-1),1.,atol=2.e-6)
    with np.load(model.with_suffix('.npz')) as file:
        assert np.array_equal(file['labels'][:n],y)
        assert np.array_equal(file['pred_cnn'][:n],p.argmax(1))
    draw=np.random.default_rng(373033+cut)
    permutations=np.stack([draw.permutation(L) for _ in range(g)])
    signs=draw.integers(2,size=(g,L))
    assert np.array_equal(permutations,z['permutations']) and np.array_equal(signs,z['signs'])
    o,c=np.split(z['programs'].astype(int),2,3)
    assert np.all(np.sort(o,axis=3)==np.arange(L)) and np.isin(c,(0,1)).all()
    expected=np.argsort(permutations,axis=1)
    right=o==expected[:,None,None]
    directed=right&(c==signs[:,None,None])
    exact=directed.all(-1)
    if exact.any():
        gold=np.broadcast_to(p[:,None,None],a.shape)
        assert np.max(abs(a-gold)[exact[groups]])<4.e-5
    i,j=map(methods.index,('line','line-entropy'))
    assert np.array_equal(o[:,:,i],o[:,:,j])
    assert np.all((c[:,:,i]^c[:,:,j]).std(-1)==0)
    geom=np.stack([exact,right.all(-1),directed.mean(-1)],-1).astype(float)*100.
    q=np.concatenate([a,np.broadcast_to(p[:,None,None],(n,3,1,8))],2)
    geom=np.concatenate([geom,np.full((g,3,1,3),100.)],2)
    names=methods+['original']
    p=p/p.sum(-1,keepdims=True)
    q=q/q.sum(-1,keepdims=True)
    lp=np.log(p.clip(min=1.e-35));lq=np.log(q.clip(min=1.e-35))
    kl=(p[:,None,None]*(lp[:,None,None]-lq)).sum(3)
    assert np.min(kl)>-1.e-8
    nll=-lq[np.arange(n),:,:,y]
    pred=q.argmax(3)
    values=np.stack([100.*(pred==y[:,None,None]),100.*(pred==p.argmax(1)[:,None,None]),nll,kl],-1)
    total=np.zeros((g,3,len(names),4));np.add.at(total,groups,values)
    dur=[dict(seed=seed,cut=cut,method=tag,groups=g,total_cpu_ms=float(ms),per_group_ms=float(ms)/g)
         for tag,ms in zip(z['cost_names'].tolist(),z['cost_ms'])]
    return names,total,geom,rows,groups,y,p,dur

def summarize():
    rows=[];effects=[];runtime=[];refs={};splits=[]
    for cut in CUTS:
        t=[];e=[]
        for s in SEEDS:
            labels,totals,geometry,ids,assigned,y,p,dur=read(s,cut);runtime.extend(dur)
            if t:
                assert names==labels
                assert np.array_equal(groups,assigned) and np.array_equal(query_labels,y)
            if s in refs:
                b,c,d=refs[s]
                assert np.array_equal(ids,b) and np.array_equal(c,assigned) and np.allclose(p,d,atol=4.e-5)
            else:refs[s]=ids,assigned,p
            t.append(totals);e.append(geometry);names=labels
            groups=assigned;query_labels=y
        frequencies=np.bincount(groups);g=len(frequencies);n=len(groups)
        rng=np.random.default_rng(825411)
        weights=rng.multinomial(g,np.full(g,1/g),size=100 if SMOKE else 10000)
        def pool(w,x,z):
            a=(w@x.reshape(g,-1))/(w@frequencies)[:,None]
            b=(w@z.reshape(g,-1))/w.sum(1,keepdims=True)
            return np.concatenate([a.reshape(len(w),3,len(names),4),b.reshape(len(w),3,len(names),3)],3)
        reps=pool(weights,np.mean(t,0),np.mean(e,0))
        point=np.concatenate([pool(np.ones((1,g)),a,b) for a,b in zip(t,e)])
        for k,m in enumerate(BUDGET):
            def metric(i,j=None):
                out=dict(cut=cut,examples=m,groups=g,queries=n)
                if j is None:out['method']=names[i]
                else:out.update(left=names[i],right=names[j])
                def select(x):return x[:,k,i] if j is None else x[:,k,i]-x[:,k,j]
                lo,hi=np.percentile(select(reps),[2.5,97.5],axis=0)
                data=select(point)
                for key,v,l,h in zip(METRICS,data.mean(0),lo,hi):
                    out[key]=v;out[key+'_lo']=l;out[key+'_hi']=h
                for seed,values in zip(SEEDS,data):
                    for key,v in zip(METRICS,values):out[key+'_'+str(seed)]=v
                return out
            main=names.index('pink')
            for i,key in enumerate(names):
                r=metric(i);rows.append(r)
                if key in ('pink','white','real','unadjusted','line-entropy','original','other','time','frequency'):
                    print(cut,m,key,*(round(r[j],2) for j in ('accuracy','agreement','exact')))
                if main!=i:effects.append(metric(main,i))
    point=next(r for r in rows if r['cut']==4 and r['examples']==4 and r['method']=='pink')
    main=next(r for r in effects if r['cut']==4 and r['examples']==4 and r['right']=='white')
    primary=dict(**main,point=point['accuracy'],test_passed=point['accuracy']>=90. and main['accuracy_lo']>0.)
    save([primary],'sound_primary.csv');save(rows,'sound_means.csv');save(effects,'sound_effects.csv');save(runtime,'sound_cost.csv')
    print('verified',len(rows),'means and',len(effects),'contrasts, disjoint groups',g)
if __name__=='__main__':summarize()
