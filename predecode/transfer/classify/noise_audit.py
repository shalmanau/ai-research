"""Independent metrics for the predeclared transfer of synthetic feature templates."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import hashlib,sys,csv,math
from pathlib import Path
import numpy as np
SMOKE='--smoke' in sys.argv
SAVED=Path('results/classify')
BASE=Path('cache/classify-smoke') if SMOKE else SAVED
SEEDS=(173,821)
PRIMARY='a1.0-c85'
CONTROL='a0.0-c85'
METRICS=('agreement','exact','order','bits_signed','kl','accuracy')
def save(rows,file):
    with (BASE/file).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def read(task,seed,cut,k):
    src=BASE/f'noise-{task}-{seed}-{cut}-{k}.npz'
    with np.load(src) as f:d={key:f[key] for key in f.files}
    model=Path('../data/classify')/f'tree-cifar-{seed}.pt'
    assert d['model_hash'].item()==hashlib.sha256(model.read_bytes()).hexdigest()
    rows=d['rows'];n=len(rows);L=6 if cut==4 else 4
    assert rows.shape==((5 if SMOKE else 588),17) and np.unique(rows).size==rows.size
    with np.load(SAVED/f'spatial-{task}-pixel.npz') as prev:assert np.array_equal(rows,prev['rows'][:n])
    seed_map=(78091 if task=='cifar' else 193028)+cut
    gen=np.random.default_rng(seed_map)
    pi=np.stack([gen.permutation(L) for _ in range(n)]);sign=gen.integers(2,size=(n,L))
    assert np.array_equal(pi,d['permutations']) and np.array_equal(sign,d['signs'])
    names=d['methods'].tolist();m=len(names);count=128 if SMOKE else 4096
    expected=[f'a{a:.1f}-c{c}' for a in (0.,.5,1.,1.5,2.) for c in (0,85,100)]
    expected+=[f'n{a}' for a in (1,4,16,64,256,1024,4096) if a<count]
    expected+=['real','real-raw',PRIMARY+'-raw','other','init','channels','reflect','reflect-exact','unadjusted']
    if k==4:expected+=['dp','dp-next','dp-all','dp-entropy','dp-info']
    assert len(set(names))==m and sorted(expected)==sorted(names)
    a=d['program'].astype(int);p=d['original'].astype(float);q=d['answers'].astype(float)
    assert a.shape==(n,m,2*L) and p.shape==(n,10) and q.shape==(n,m,10)
    for x in (p,q):
        assert np.isfinite(x).all() and (x>=0).all() and np.allclose(x.sum(-1),1.,atol=2.e-6)
    idx,dirs=np.split(a,2,axis=-1)
    assert (np.sort(idx,axis=2)==np.arange(L)).all() and np.isin(dirs,(0,1)).all()
    true_bits=pi[np.arange(n)[:,None,None],idx]==np.arange(L)
    signed=true_bits&(dirs==sign[:,None])
    exact=signed.all(2)
    if np.any(exact):
        ref=np.broadcast_to(p[:,None],q.shape)
        assert np.max(abs(ref[exact]-q[exact]))<4.e-5
    main=names.index(PRIMARY)
    horizontal=np.zeros(L,int);horizontal[:L//2]=1
    mirror_check=dict(task=task,seed=seed,cut=cut,examples=k,groups=n)
    for j,key in enumerate(('reflect-exact','reflect')):
        i=names.index(key)
        eq1=(idx[:,main]==idx[:,i]).all(1)
        eq2=((dirs[:,main]^horizontal)==dirs[:,i]).all(1)
        if j==0:
            # Ties can affect signs only. They are reported explicitly.
            assert eq1.all()
        mirror_check[key+'_order_pct']=100.*eq1.mean()
        mirror_check[key+'_full_pct']=100.*(eq1&eq2).mean()
    predicted=q.argmax(2);agreement=(predicted==p.argmax(1)[:,None])
    labels=d['labels']
    if task=='cifar100':
        assert labels.size==0;acc=np.full((n,m),np.nan)
    else:
        if not SMOKE:
            with np.load(model.with_suffix('.npz')) as file:
                assert np.array_equal(labels,file['labels'][rows[:,16]])
                older=file['pred_cnn'][rows[:,16]]
                mismatch=p.argmax(1)!=older
                if mismatch.any():
                    s=np.sort(p[mismatch],1);assert np.max(s[:,-1]-s[:,-2])<1.e-4
        acc=(predicted==labels[:,None])*100.
    pn=p/p.sum(-1,keepdims=True)
    qn=q/q.sum(-1,keepdims=True)
    lp=np.log(pn.clip(min=1.e-40));lq=np.log(qn.clip(min=1.e-40))
    kl=(pn[:,None]*(lp[:,None]-lq)).sum(2)
    assert np.min(kl)>-1.e-8
    values=np.stack([100.*agreement,100.*exact,100.*true_bits.all(2),100.*signed.mean(2),kl,acc],2)
    clean=np.mean(p.argmax(1)==labels)*100. if task=='cifar' else np.nan
    costs=[]
    cost=dict(zip(d['cost_names'].tolist(),d['cost_ms']))
    for key,v in cost.items():
        if key=='distinct-query-count':continue
        denom=cost['distinct-query-count'] if key=='distinct-suffix' else n
        costs.append(dict(task=task,cut=cut,examples=k,seed=seed,method=key,runs=denom,cpu_ms=v,per_call_ms=v/denom))
    return names,values,p,clean,costs,mirror_check

def run():
    reference={};totals=[];effects=[];checks=[];dur=[];primary=None
    for task in ('cifar100','cifar'):
        rng=np.random.default_rng(94581 if task=='cifar100' else 94582)
        n=5 if SMOKE else 588
        b=100 if SMOKE else 10000
        W=rng.multinomial(n,np.full(n,1/n),size=b)/n
        for cut in (4,8):
            for k in (1,4,16):
                trials=[];clean=[]
                for seed in SEEDS:
                    keys,data,p,orig,cost,mirror=read(task,seed,cut,k)
                    if trials:assert keys==names
                    names=keys
                    ident=(task,seed)
                    if ident not in reference:reference[ident]=p
                    else:assert np.allclose(reference[ident],p,atol=4.e-5)
                    trials.append(data);clean.append(orig);checks.append(mirror);dur.extend(cost)
                x=np.stack(trials);mean=x.mean(0)
                draws=(W@mean.reshape(n,-1)).reshape(b,len(names),len(METRICS))
                def summary(i,j=None):
                    row=dict(task=task,cut=cut,examples=k,groups=n,original_accuracy=np.mean(clean))
                    if j is None:row.update(method=names[i])
                    else:row.update(left=names[i],right=names[j])
                    def select(seq):return seq[:,i] if j is None else seq[:,i]-seq[:,j]
                    lo,hi=np.percentile(select(draws),[2.5,97.5],axis=0)
                    for key,v,a,h in zip(METRICS,select(mean).mean(0),lo,hi):
                        row[key]=v;row[key+'_lo']=a;row[key+'_hi']=h
                    for trial,seed in zip(x,SEEDS):
                        for key,v in zip(METRICS,select(trial).mean(0)):row[key+'_'+str(seed)]=v
                    return row
                main=names.index(PRIMARY)
                for i,key in enumerate(names):
                    row=summary(i);totals.append(row)
                    if i!=main:effects.append(summary(main,i))
                    if key in (PRIMARY,CONTROL,'other','real','init','unadjusted','reflect','dp-next'):
                        print(task,cut,k,key,*(round(row[k],2) for k in ('agreement','exact','accuracy')))
                if task=='cifar100' and cut==4 and k==4:
                    primary=summary(main,names.index(CONTROL));point=summary(main)
                    threshold=point['agreement']>=80. and primary['agreement_lo']>0.
                    primary.update(point_agreement=point['agreement'],ci_low=point['agreement_lo'],ci_high=point['agreement_hi'],test_passed=threshold)
                    print('PRIMARY',primary,flush=True)
    assert primary is not None
    save(totals,'noise_means.csv');save(effects,'noise_effects.csv');save(dur,'noise_cost.csv')
    save(checks,'noise_mirror.csv');save([primary],'noise_primary.csv')
    print('verified',len(totals),'means',len(effects),'contrasts',len(checks),'mirror checks',flush=True)
if __name__=='__main__':run()
