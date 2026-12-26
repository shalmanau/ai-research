"""Mechanism audit on already frozen templates. No query or labels used."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,csv,time
import numpy as np
from scipy.optimize import linear_sum_assignment
import axis_adapter
import torch as t
from noise import (PRIMARY,CONTROL,index,align,stats,swaps,norm,moments,OUT,SMOKEDIR,SEEDS,CUTS,
                   BUDGET,image_file,patches,CNN,cifar100,digest)
SMOKE='--smoke' in sys.argv
BASE=SMOKEDIR if SMOKE else OUT
NAMES=('intact','marginals','cross')
TYPES=(CONTROL,PRIMARY,'real')
def store(output,name):
    with (BASE/name).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=output[0]);writer.writeheader();writer.writerows(output)
def isolate(kernel):
    """Delete the orientation contribution of either directional cross terms or marginals."""
    A=kernel.copy();c=(A.shape[2]-1)//2
    P=A.copy();D=A[:,:c,c:2*c]
    P[:,:c,c:2*c]=P[:,c:2*c,:c]=.5*(D+D.transpose(0,2,1))
    C=A.copy();C[:,:c,:c]=C[:,c:2*c,c:2*c]=.5*(A[:,:c,:c]+A[:,c:2*c,c:2*c])
    ab=.5*(A[:,:c,-1]+A[:,c:2*c,-1])
    C[:,:c,-1]=C[:,c:2*c,-1]=C[:,-1,:c]=C[:,-1,c:2*c]=ab
    S=A+swaps(A)
    assert np.allclose(S,P+swaps(P),atol=1.e-10) and np.allclose(S,C+swaps(C),atol=1.e-10)
    assert np.allclose(swaps(A)-A,(swaps(P)-P)+(swaps(C)-C),atol=1.e-10)
    return A,P,C
def one(signal,k,cut,task,seed,kernels,model_hash,rows_override):
    with np.load(BASE/f'noise-{task}-{seed}-{cut}-{k}.npz') as raw:
        rows=raw['rows'];pi=raw['permutations'];mask=raw['signs']
        target=raw['program'];keys=raw['methods'].tolist()
        assert raw['model_hash'].item()==model_hash
    n,L=pi.shape;actual=np.argsort(pi,axis=1)
    measured=np.stack([index(a,s) for a,s in zip(pi,mask)])
    channels=signal.shape[-1]
    bank=np.stack([np.stack(isolate(kernels[key])) for key in TYPES])
    Z=np.stack([bank,swaps(bank)]).reshape(2*len(TYPES)*len(NAMES)*L,-1)
    groups=[]
    for i in range(0,n,24):
        sl=slice(i,i+24)
        ids=rows[sl,:k] if rows_override is None else rows_override[sl,:k]
        x=align(signal[ids],measured[sl])
        obs=moments(norm(x)).reshape(len(ids)*L,-1)
        costs=(Z@obs.T).reshape(2,len(TYPES),len(NAMES),L,len(ids),L).transpose(4,1,2,0,3,5)
        groups.append(costs)
        if i==0:
            width=math.isqrt(x.shape[2])
            for row in range(min(3,len(x))):
                batch=x[row].reshape(k,width,width,channels)
                pair=axis_adapter.orientation_costs(kernels[PRIMARY],batch)
                assert np.allclose(np.stack(pair),costs[row,1,0],atol=.00005,rtol=1.e-6)
                selected=axis_adapter.choose(*pair)
                program=target[row,keys.index(PRIMARY)]
                assert np.array_equal(np.r_[selected.order,selected.directions],program)
                assert np.array_equal(selected.apply(batch).reshape(x[row].shape),x[row][:,selected.spatial_index])
    f,r=np.split(np.concatenate(groups),2,3);f=f.squeeze(3);r=r.squeeze(3)
    cost=np.minimum(f,r)
    order=np.stack([linear_sum_assignment(c)[1] for c in cost.reshape(-1,L,L)]).reshape(n,len(TYPES),len(NAMES),L)
    signs=np.take_along_axis(f>r,order[...,None],4)[...,0]
    for j,key in enumerate(TYPES):
        program=target[:,keys.index(key)]
        assert np.array_equal(order[:,j,0],program[:,:L]) and np.array_equal(signs[:,j,0],program[:,L:])
    correct_axis=order==actual[:,None,None]
    correct_sign=signs==mask[:,None,None]
    direction=np.take_along_axis(r-f,actual[:,None,None,:,None],4)[...,0]
    margin=direction*(1-2*mask[:,None,None])
    assert np.allclose(margin[:,:,0],margin[:,:,1]+margin[:,:,2],atol=1.e-7)
    agree=(margin>1.e-8).astype(float)+.5*(abs(margin)<=1.e-8).astype(float)
    tie=(abs(margin)<=1.e-8)
    np.savez_compressed(BASE/f'noise-bits-{task}-{seed}-{cut}-{k}.npz',primary_costs=np.stack([f[:,1,0],r[:,1,0]],1),margin=margin,order=order.astype('int8'),
                        signs=signs,correct_axis=correct_axis,correct_sign=correct_sign,types=TYPES,methods=NAMES)
    return np.stack([correct_axis,correct_axis&correct_sign,agree,tie,margin],-1)
def summarize(records):
    rows=[];effects=[]
    rng=np.random.default_rng(1088859)
    for (task,cut,k),trials in records.items():
        assert len(trials)==2
        n=len(trials[0]);L=trials[0].shape[-2]
        raw=np.stack(trials)
        known=raw[...,2]
        ex=raw[...,1].all(-1).mean(0)
        axes=raw[...,0].all(-1).mean(0)
        mean=known.mean((0,4))
        for j,key in enumerate(TYPES):
            for m,name in enumerate(NAMES):
                samples=raw[:,:,j,m]
                rec=dict(task=task,cut=cut,examples=k,template=key,component=name,groups=n)
                for q in range(-1,L//2):
                    a=samples if q==-1 else samples[:,:,[q,L//2+q]]
                    rows.append(dict(**rec,scale=q,axis_pct=100*a[...,0].mean(),signed_axis_pct=100*a[...,1].mean(),
                                     known_sign_pct=100*a[...,2].mean(),tie_pct=100*a[...,3].mean(),mean_margin=a[...,4].mean(),
                                     all_axes_pct=100.*axes[:,j,m].mean(),exact_layout_pct=100.*ex[:,j,m].mean()))
        dif=[]
        pairs=[(0,1),(0,2),(1,2)]
        for a,b in pairs:
            dif.append(np.stack([mean[:,:,a]-mean[:,:,b],ex[:,:,a]-ex[:,:,b]],-1))
        z=np.stack(dif,1).reshape(n,-1)
        dist=[]
        for _ in range(1 if SMOKE else 10):
            W=rng.multinomial(n,np.full(n,1/n),size=10 if SMOKE else 1000)
            dist.append(W@z/n)
        q=np.percentile(np.concatenate(dist),[2.5,97.5],axis=0).reshape(2,len(pairs),len(TYPES),2)
        for i,(a,b) in enumerate(pairs):
            for j,key in enumerate(TYPES):
                mean_value=dif[i][:,j].mean(0)*100
                bounds=q[:,i,j]*100
                effects.append(dict(task=task,cut=cut,examples=k,template=key,left=NAMES[a],right=NAMES[b],
                                    known_sign_diff=mean_value[0],known_sign_lo=bounds[0,0],known_sign_hi=bounds[1,0],
                                    exact_diff=mean_value[1],exact_lo=bounds[0,1],exact_hi=bounds[1,1]))
    store(rows,'noise_bits.csv');store(effects,'noise_bits_effects.csv')
    print('verified',len(rows),'margins and',len(effects),'effects',flush=True)
@t.inference_mode()
def run():
    data={}
    for task in ('cifar100','cifar'):
        x=t.from_numpy(cifar100()) if task=='cifar100' else patches(image_file(task,'test')[0])
        with np.load(OUT/f'spatial-{task}-pixel.npz') as prev:rows=prev['rows']
        if SMOKE:rows=rows[:5]
        # Only the sixteen calibration maps. No target query enters the mechanism audit.
        x=x.index_select(0,t.from_numpy(rows[:,:16].reshape(-1)))
        physical=np.arange(len(x)).reshape(-1,16)
        for seed in SEEDS:
            model=Path('../data/classify')/f'tree-cifar-{seed}.pt'
            net=CNN(12,10,False)
            net.load_state_dict(t.load(model,weights_only=True,map_location='cpu')['cnn']);net.eval()
            for cut,signal in stats(net,x):
                with np.load(BASE/f'noise-prior-{seed}-{cut}.npz') as stored:kernels={key:stored[key] for key in TYPES}
                for k in BUDGET:
                    value=one(signal,k,cut,task,seed,kernels,digest(model),physical)
                    data.setdefault((task,cut,k),[]).append(value)
                print('replayed calibration',task,seed,cut,flush=True)
        del x
    summarize(data)
if __name__=='__main__':run()
