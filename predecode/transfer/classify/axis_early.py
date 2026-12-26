"""Evaluate post-hoc adaptive calibration without consulting the test item."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv,itertools,numpy as np
from axis_adapter import choose,template,calibrate
from scipy.special import expit
BASE=Path('results/classify')
SEEDS=(173,821)
KS=np.array([1,4,16])
def save(rows,name):
    with (BASE/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def confidence(values,k):
    b,_,L,_=values.shape
    beta=k*(1<<L)/4.
    c=beta*(values-values.min((1,3))[:,None,:,None])
    row=-np.logaddexp(-c[:,0],-c[:,1])
    cost=np.min(c,axis=1)
    D={0:np.zeros(b)}
    for mask in range(1,1<<L):
        i=mask.bit_count()-1
        D[mask]=np.logaddexp.reduce([D[mask^(1<<j)]-row[:,i,j] for j in range(L) if (mask>>j)&1])
    programs=[choose(x[0],x[1]) for x in values]
    order=np.array([s.order for s in programs]);dirs=np.array([s.directions for s in programs])
    selected=cost[np.arange(b)[:,None],np.arange(L)[None],order].sum(1)
    prob=np.exp(-selected-D[(1<<L)-1])
    gap=np.asarray([s.gap for s in programs])*beta
    bound=expit(gap-math.log((1<<L)*math.factorial(L)-1))
    assert np.all(bound<=prob+1.e-9) and np.all(prob<=1+1.e-9)
    return np.stack([gap,bound,prob],1),np.concatenate([order,dirs],1)
def check():
    rng=np.random.default_rng(1284);count=0
    for L in (1,2,3,4,5):
        x=rng.random((8,2,L,L));x[1]=0
        for k in KS:
            scores,code=confidence(x,k)
            for i,y in enumerate(x):
                all_values=[]
                for p in itertools.permutations(range(L)):
                    a=y[:,np.arange(L),p]
                    signs=np.asarray(list(itertools.product((0,1),repeat=L)))
                    all_values.extend(a[signs,np.arange(L)].sum(1))
                e=np.sort(all_values);delta=k*(1<<L)/4.*(e-e[0])
                assert np.isclose(delta[1],scores[i,0])
                assert np.isclose(1/np.exp(-delta).sum(),scores[i,2])
                count+=1
    layout=np.array([2,0,3,1]);p=np.arange(16);ab=np.zeros(16,int)
    for i,b in enumerate(layout):ab|=((p>>i)&1)<<b
    ab^=13
    ref=rng.standard_normal((16,4,4,3),dtype='float32')
    shifted=ref.reshape(16,16,3)[:,ab].reshape(16,4,4,3)
    adapter=calibrate(template(ref),shifted)
    assert np.array_equal(adapter.apply(shifted),ref)
    print('compared with brute force',count,'cases, and exact template round-trip')
def collect(task,cut):
    answers=[];scores=[]
    for seed in SEEDS:
        cases=[];measure=[]
        for k in KS:
            with np.load(BASE/f'noise-bits-{task}-{seed}-{cut}-{k}.npz') as raw:signals,order=confidence(raw['primary_costs'],int(k))
            with np.load(BASE/f'noise-{task}-{seed}-{cut}-{k}.npz') as raw:
                i=raw['methods'].tolist().index('a1.0-c85')
                assert np.array_equal(order,raw['program'][:,i])
                ref=raw['original'];a=raw['answers'][:,i]
                mask=raw['signs'];p=raw['permutations'];labels=raw['labels']
            truth=np.column_stack([np.argsort(p,axis=1),mask])
            exact=np.all(order==truth,axis=1)
            agree=a.argmax(1)==ref.argmax(1)
            acc=a.argmax(1)==labels if len(labels) else np.full(len(a),np.nan)
            cases.append(np.column_stack([exact,agree,acc])*100.)
            measure.append(signals)
        answers.append(np.stack(cases,1));scores.append(np.stack(measure,1))
    return np.stack(answers),np.stack(scores)
def route(z):
    z=z.copy();z[:,:,2]=True
    return z.argmax(2)
def use(data,stop):
    return np.take_along_axis(data,stop[:,:,None,None],axis=2)[:,:,0]
def adapt(train,gains):
    gaps=gains[...,0]
    values=np.r_[0.,np.nextafter(np.unique(gaps[:,:,:2]),np.inf),np.inf]
    for q in values:
        z=route(gaps>=q)
        if use(train,z)[...,0].mean()>=99.5:return q
    raise AssertionError('No valid threshold on calibration split')
def summary(cut,task,data,scores,threshold,W):
    out=[]
    options={f'fixed-{k}':np.full(data.shape[:2],i) for i,k in enumerate(KS)}
    options.update(bound99=route(scores[...,1]>=.99),exact99=route(scores[...,2]>=.99),
                   calibrated=route(scores[...,0]>=threshold))
    for key,stop in options.items():
        picked=use(data,stop)
        freq=np.eye(3)[stop]
        random=np.sum(freq.mean(1)[:,None,:,None]*data,axis=2)
        row=dict(cut=cut,task=task,method=key,threshold=threshold if key=='calibrated' else '',
                 mean_examples=KS[stop].mean(),**{f'fraction_{k}':freq[:,:,i].mean() for i,k in enumerate(KS)})
        overall=picked.mean((0,1));base=random.mean((0,1))
        bootstrap=W@picked.mean(0)
        random_bootstrap=np.zeros_like(bootstrap)
        for s in range(len(SEEDS)):
            cnt=W@freq[s]
            averages=(W@data[s].reshape(data.shape[1],-1)).reshape(len(W),3,3)
            random_bootstrap+=np.sum(cnt[:,:,None]*averages,axis=1)/len(SEEDS)
        for j,label in enumerate(('exact','agreement','accuracy')):
            lo,hi=np.percentile(bootstrap[:,j],[2.5,97.5])
            effect=bootstrap[:,j]-random_bootstrap[:,j];a,b=np.percentile(effect,[2.5,97.5])
            row[label]=overall[j];row[label+'_lo']=lo;row[label+'_hi']=hi
            row[label+'_random']=base[j];row[label+'_gain']=overall[j]-base[j]
            row[label+'_gain_lo']=a;row[label+'_gain_hi']=b
        out.append(row)
        print(cut,task,key,'calibration size',round(row['mean_examples'],2),'exact',round(row['exact'],2),
              'agreement',round(row['agreement'],2),'gain',round(row['agreement_gain'],2),flush=True)
    return out
def run():
    check()
    records=[]
    W=np.random.default_rng(14786).multinomial(588,np.full(588,1/588),size=10000)/588
    for cut in (4,8):
        x,train=collect('cifar',cut)
        threshold=adapt(x,train)
        records.extend(summary(cut,'cifar',x,train,threshold,W))
        x,test=collect('cifar100',cut)
        records.extend(summary(cut,'cifar100',x,test,threshold,W))
    save(records,'axis_early.csv')
if __name__=='__main__':run()
