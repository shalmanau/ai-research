"""Vary only reference pair counts and covariance ridge at the second MaxPool."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,time,itertools,resource
import numpy as np
import torch as t
import noise
from directed import blocks
from noise import norm,stats,moments,swaps,cifar100,OUT,SMOKEDIR,SEEDS,CNN,index,align,PRIMARY
t.set_num_threads(1)
BASE=SMOKEDIR if '--smoke' in sys.argv else OUT
COUNTS=(1,2,3,4,6,8,10,12,14,16,20,24,28,32,40,48,56,64,80,96,112,128,160,192,256)
RIDGE=np.array([.001,.01,.1,1.])
DRAWS=(74027,74028,74029,74030,74031)
PAIRS=(8,4,2)
ARCH=Path('../data/classify')

def kernels(source,permutation,h):
    b,n,c=source.shape;assert (b,n,c)==(256,16,48)
    width=2*c
    fitted=[];ranks=[];ratios=[]
    for count in COUNTS:
        y=norm(source[None,:count])[0]
        A=[]
        for j in range(4):
            q=blocks(y,j)
            if h!=8:q=np.take_along_axis(q,permutation[:count,j,:h,None],1)
            A.append(q.reshape(-1,width).astype(float))
        A=np.stack(A);mu=A.mean(1);centered=A-mu[:,None]
        cov=centered.transpose(0,2,1)@centered/(count*h)
        e,V=np.linalg.eigh(cov)
        rank=(e>e[:,-1,None]*1.e-8).sum(1)
        assert np.all(rank<=min(count*h-1,width))
        ranks.append(rank)
        scale=RIDGE[:,None,None]*np.maximum(e.mean(),1.e-12)
        denom=e[None]+scale
        ratio=denom[:,:,-1]/denom[:,:,0]
        assert np.min(denom)>0
        ratios.append(ratio)
        aug=np.concatenate([np.broadcast_to(np.eye(width),cov.shape),-mu[:,:,None]],-1)
        rot=V.transpose(0,2,1)@aug
        K=rot.transpose(0,2,1)[None]@(rot[None]/denom[:,:,:,None])
        fitted.append(K)
    return np.stack(fitted),np.stack(ranks),np.stack(ratios)
def replay(W,obs,pi,sign):
    row_count=len(obs);L=4
    K=W.reshape(-1,L,97,97)
    design=np.stack([K,swaps(K)]).reshape(2*len(K)*L,-1)
    scores=(design@obs.reshape(row_count*L,-1).T).reshape(2,len(K),L,row_count,L).transpose(0,1,3,2,4)
    f,r=scores
    perm=np.asarray(list(itertools.permutations(range(L))))
    costs=np.minimum(f,r)[:,:,np.arange(L)[None,:],perm].sum(3)
    best=costs.argmin(2)
    order=perm[best]
    orient=np.take_along_axis(f>r,order[:,:,:,None],3)[...,0]
    axis=order==np.argsort(pi,axis=1)[None]
    exact=axis&(orient==sign[None])
    gaps=np.partition(costs,1,axis=2)[:,:,:2]
    tied=np.isclose(gaps[:,:,0],gaps[:,:,1],rtol=0.,atol=1.e-9)
    outputs=np.stack([exact.all(2),axis.all(2),exact.sum(2),tied],2)
    return outputs.astype('int8').reshape(len(COUNTS),len(RIDGE),row_count,4)
@t.inference_mode()
def run():
    smoke='--smoke' in sys.argv
    values=t.from_numpy(cifar100())
    for seed in SEEDS[:1] if smoke else SEEDS:
        net=CNN(12,10,False)
        net.load_state_dict(t.load(ARCH/f'tree-cifar-{seed}.pt',map_location='cpu',weights_only=True)['cnn']);net.eval()
        with np.load(OUT/f'noise-cifar100-{seed}-8-4.npz') as prev:
            rows,pi,sign=[prev[k] for k in ('rows','permutations','signs')]
            keys=prev['methods'].tolist();pred=prev['program']
        if smoke:rows=rows[:8];pi=pi[:8];sign=sign[:8];pred=pred[:8]
        features=values.index_select(0,t.from_numpy(rows[:,:4].reshape(-1)))
        signals=dict(stats(net,features))[8].reshape(len(rows),4,16,48)
        mapped=np.stack([index(a,s) for a,s in zip(pi,sign)])
        obs=[]
        for i in range(0,len(rows),32):
            sl=slice(i,i+32)
            obs.append(moments(norm(align(signals[sl],mapped[sl]))))
        obs=np.concatenate(obs)
        for draw in DRAWS[:1] if smoke else DRAWS:
            out=BASE/f'density-{seed}-{draw}.npz'
            if out.exists() and not smoke:continue
            noise.FIELD_SEED=draw
            field=noise.fields(256,1.,.85)
            ref=dict(stats(net,field))[8]
            order=np.random.default_rng(draw+52784).random((256,4,8)).argsort(axis=2)
            records=[];ranks=[];ratios=[]
            for h in PAIRS:
                start=time.monotonic()
                W,rank,cond=kernels(ref,order,h)
                measures=replay(W,obs,pi,sign)
                if h==8 and draw==74027:
                    expected=np.concatenate([np.argsort(pi,axis=1),sign],axis=1)
                    for n in (1,4,16,64,256):
                        key=keys.index('n'+str(n))
                        actual=(pred[:,key]==expected).all(1)
                        assert np.array_equal(actual,measures[COUNTS.index(n),0,:,0])
                records.append(measures);ranks.append(rank);ratios.append(cond)
                print(seed,draw,h,'seconds',round(time.monotonic()-start,1),'peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
                del W
            np.savez_compressed(out,counts=COUNTS,pairs=PAIRS,ridge=RIDGE,summary=np.stack(records),
                                numerical_rank=np.stack(ranks),condition=np.stack(ratios))
        del obs
if __name__=='__main__':run()
