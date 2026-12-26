"""Measure the predicted seam defect and the correction using explicit zero exterior."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,ctypes,itertools,subprocess,csv,json,hashlib,time,io
import numpy as np
from spatial import OUT,build,check,infer,energy,symmetries,address
def mnist():
    import pyarrow.parquet as pq
    from PIL import Image
    from run import get
    p=get('mnist-test.parquet','https://huggingface.co/datasets/ylecun/mnist/resolve/77f3279092a1c1579b2250db8eafed0ad422088c/mnist/test-00000-of-00001.parquet',
          'd49fcf556ce25b002b302e318ce4a11098bbfe5d4499c3f35d7c72297c52374b')
    rows=[]
    for batch in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['image'],use_threads=False):
        for rec in batch[0].to_pylist():
            rows.append(np.array(Image.open(io.BytesIO(rec['bytes']))))
    assert len(rows)==10000
    return np.stack(rows)
def seam(data,side):
    B,n,c=data.shape
    L=math.isqrt(n)
    v=data.reshape(B,L,L,c).astype('int64')
    if side==0:v=v.transpose(0,2,1,3)
    a=v[:,L//2-1];b=v[:,L//2];ell=v[:,0];r=v[:,-1]
    assert not np.any(ell) and not np.any(r)
    old=((ell-r)**2-(a-b)**2).sum((1,2))
    new=2*(a*b-ell*r).sum((1,2))
    return np.stack([old,new],1).cumsum(0)[[0,3,15]]
def audit(task,mode,raw,ordinary,padded):
    from photo import format_values,index
    from run import patches
    x=format_values(patches(raw).numpy(),mode)
    L=x.shape[1].bit_length()-1;m=L//2
    if task=='mnist':
        rng=np.random.default_rng(591311)
        n=len(x)//17
        rows=rng.permutation(len(x))[:17*n].reshape(-1,17)
        pi=np.stack([rng.permutation(L) for _ in range(n)])
        sign=rng.integers(2,size=(n,L))
    else:
        source='fashion' if task=='fashion' else 'cifar'
        with np.load(OUT/f'spatial-{source}-{mode}.npz') as prev:
            rows,pi,sign=[prev[k] for k in ('rows','permutations','signs')]
            if task=='fashion':stored=prev['learned']
    assert np.unique(rows).size==rows.size
    observed=np.stack([index(a,s) for a,s in zip(pi,sign)])
    t0=time.monotonic();on=[];off=[];dur=[];shifts=[]
    for j in range(0,len(rows),32):
        key=slice(j,j+32)
        batch=x[rows[key,:16]]
        active=np.take_along_axis(batch,observed[key,None,:,None],axis=2)
        start=time.process_time_ns()
        on.append(infer(padded,active))
        dur.append((time.process_time_ns()-start)/1.e6)
        if task!='fashion':off.append(infer(ordinary,active))
        for i,z in enumerate(batch):
            result=[]
            for side,b in enumerate((m-1,L-1)):
                shift=seam(z,side)
                if i==0:
                    y=z[:,np.arange(1<<L)^(1<<b)]
                    for a,k in enumerate((1,4,16)):
                        for q in (0,1):assert int(shift[a,q])==energy(y[:k],q)-energy(z[:k],q)
                result.append(shift)
            shifts.append(np.stack(result,axis=1))
    first=stored if task=='fashion' else np.concatenate(off)
    second=np.concatenate(on)
    d=np.stack(shifts);d4=symmetries(m)
    stats=[]
    for a,k in enumerate((1,4,16)):
        adv_open=np.any(d[:,a,:,0]<0,1)
        adv_zero=np.any(d[:,a,:,1]<0,1)
        assert not adv_zero.any()
        for name,all_rows in (('open',first),('zero',second)):
            z=all_rows[:,a]
            route=np.stack([address(r[2:2+L],r[2+L:2+2*L]) for r in z])
            actual=np.take_along_axis(observed,route,axis=1)
            exact=np.any(np.all(d4[None]==actual[:,None,:],2),1)
            if name=='open':assert not (exact&adv_open).any()
            for i in range(0,len(rows),16):
                y=x[rows[i,:k]][:,actual[i]]
                assert energy(y,name=='zero')==z[i,0]
            strict=exact&(z[:,1]==8)
            row=dict(task=task,mode=mode,energy=name,examples=k,groups=len(rows),geometry_pct=100*exact.mean(),
                     exact=int(exact.sum()),unique_pct=100*(z[:,1]==8).mean(),strict=int(strict.sum()),
                     strict_pct=100*strict.mean(),seam_better=int(adv_open.sum() if name=='open' else adv_zero.sum()),
                     padded_joint_cpu_ms=sum(dur)/len(rows))
            stats.append(row)
            print(task,mode,k,name,'exact',row['exact'],'strict',row['strict'],'/',len(rows),
                  'seam',row['seam_better'],'elapsed',round(time.monotonic()-t0,1),flush=True)
    np.savez_compressed(OUT/f'boundary-{task}-{mode}.npz',rows=rows,permutations=pi,signs=sign,
                        learned=second,ordinary=first,shifts=d)
    return stats
if __name__=='__main__':
    a=build();b=build(True)
    check(a);check(b,True)
    from run import image_file
    from energy import write
    rows=[]
    for task in sys.argv[1:] or ('fashion','mnist','cifar-frame'):
        if task=='mnist':raw=mnist()
        elif task=='fashion':raw=image_file('fashion','test')[0]
        elif task=='cifar-frame':
            raw=image_file('cifar','test')[0].copy()
            raw[:,:2]=0;raw[:,-2:]=0;raw[:,:,:2]=0;raw[:,:,-2:]=0
        else:raise KeyError(task)
        for mode in ('pixel','patch'):
            rows.extend(audit(task,mode,raw,a,b));write(rows,'boundary.csv')
