"""Exact nearest-neighbour energy on oriented binary spatial axes of ML feature tensors."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from pathlib import Path
import math,sys,ctypes,itertools,subprocess,csv,json,hashlib,time,io
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'/'classify'
SOURCE=ROOT/'classify'/'layout_dp.cpp'
LIB=ROOT/'cache'/'classify'/'layout_cpu.so'
def build(padded=False):
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        LIB.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(SOURCE),'-o',str(LIB)],check=True)
    lib=ctypes.CDLL(str(LIB))
    fn=lib.infer_layout_padded if padded else lib.infer_layout
    fn.restype=ctypes.c_int
    fn.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,
                 np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),
                 np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')]
    return fn
def infer(fn,x):
    assert x.dtype==np.uint8
    groups,examples,n,c=x.shape
    L=n.bit_length()-1
    assert n==1<<L and examples==16
    state=np.ascontiguousarray(x.transpose(0,2,1,3))
    out=np.empty((groups,3,4+2*L),dtype=np.int64)
    assert fn(L,c,groups,state,out)==0
    return out
def address(order,sign):
    L=len(order);z=np.arange(1<<L);t=np.zeros_like(z)
    for i,b in enumerate(order):t|=(((z>>i)&1)^sign[i])<<b
    return t
def symmetries(m):
    n=1<<m;x=np.arange(n*n).reshape(n,n)
    return np.stack([np.rot90(a,r).flatten() for a in (x,x[:,::-1]) for r in range(4)])
def energy(x,padded=False):
    B,n,c=x.shape;a=math.isqrt(n);assert a*a==n
    x=x.reshape(B,a,a,c).astype('int64')
    if padded:x=np.pad(x,((0,0),(1,1),(1,1),(0,0)))
    return sum(int((np.diff(x,axis=axis)**2).sum()) for axis in (1,2))
def brute(x,padded=False):
    M,N,C=x.shape;L=N.bit_length()-1
    assert L<=6
    v=x.transpose(1,0,2).reshape(N,-1).astype(float)
    h=v@v.T
    D=np.diag(h)[None]+np.diag(h)[:,None]-2*h
    base=np.array([address(a,np.zeros(L,dtype=int)) for a in itertools.permutations(range(L))])
    layouts=(base[:,None,:]^np.arange(N)[None,:,None]).reshape(-1,N)
    grid=layouts.reshape(-1,math.isqrt(N),math.isqrt(N))
    vals=D[grid[:,1:],grid[:,:-1]].sum((1,2))+D[grid[:,:,1:],grid[:,:,:-1]].sum((1,2))
    if padded:
        e=np.diag(h)
        for part in (grid[:,:,0],grid[:,:,-1],grid[:,0,:],grid[:,-1,:]):
            vals+=e[part].sum(1)
    return int(vals.min()),int((vals==vals.min()).sum())
def check(fn,padded=False):
    rng=np.random.default_rng(832371)
    count=0
    for L in (2,4,6):
        n=1<<L;m=L//2;side=1<<m;z=np.arange(n)
        pos=np.stack([z%side,z//side,np.zeros(n,dtype=int)],1).astype(np.uint8)
        f=np.stack([pos]*16)
        perm=rng.permutation(L);sign=rng.integers(2,size=L)
        rows=address(perm,sign)
        seq=[f[:,rows],np.zeros_like(f),rng.integers(0,255,size=f.shape,dtype=np.uint8)]
        answers=infer(fn,np.stack(seq))
        for b,y in enumerate(seq):
            for j,k in enumerate((1,4,16)):
                ans=answers[b,j];cost,num=brute(y[:k],padded)
                assert (cost,num)==tuple(ans[:2]),(L,j,cost,num,ans[:2])
                selected=address(ans[2:2+L],ans[2+L:2+2*L])
                assert energy(y[:k,selected],padded)==cost
                if b==0 and not padded:
                    assert num==8 and cost==k*(2*side*(side-1))
                    assert np.any(np.all(symmetries(m)==rows[selected],1))
                if b==1:assert num==(1<<L)*math.factorial(L)
                count+=1
    L=10;Q=infer(fn,np.zeros((1,16,1<<L,1),dtype=np.uint8))[0]
    assert np.all(Q[:,1]==math.factorial(10)*1024)
    assert np.all(Q[:,-2:]==[12585,326144])
    print('matched brute-force trials',count,'large tie',Q[0,1],flush=True)

def cifar100():
    from run import get,patches
    from PIL import Image
    import pyarrow.parquet as pq
    url='https://huggingface.co/datasets/uoft-cs/cifar100/resolve/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100/test-00000-of-00001.parquet'
    digest='98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68'
    p=get('cifar100-test.parquet',url,digest)
    rows=[]
    for batch in pq.ParquetFile(p).iter_batches(batch_size=512,columns=['img'],use_threads=False):
        for rec in batch[0].to_pylist():
            rows.append(np.array(Image.open(io.BytesIO(rec['bytes']))))
    assert len(rows)==10000
    return patches(np.stack(rows)).numpy()

def layouts(task,mode,ntest,L):
    if task=='cifar100':
        gen=np.random.default_rng(912873)
        n=ntest//17
        rows=gen.permutation(ntest)[:17*n].reshape(-1,17)
        pi=np.stack([gen.permutation(L) for _ in range(n)])
        c=gen.integers(2,size=(n,L))
        return rows,pi,c
    with np.load(OUT/f'photo-{task}-{mode}.npz') as prev:
        return prev['rows'],prev['permutations'],prev['signs']

def run(fn,task,mode,features):
    from photo import format_values,index
    x=format_values(features,mode)
    L=x.shape[1].bit_length()-1
    rows,pi,sign=layouts(task,mode,len(x),L)
    m=L//2;n=len(rows);d4=symmetries(m)
    inputs=np.stack([index(p,c) for p,c in zip(pi,sign)])
    assert np.unique(rows).size==17*n
    records=[];times=[]
    tic=time.monotonic()
    for i in range(0,n,32):
        sub=x[rows[i:i+32,:16]]
        altered=np.take_along_axis(sub,inputs[i:i+32,None,:,None],axis=2)
        start=time.process_time_ns();w0=time.monotonic_ns()
        out=infer(fn,altered)
        times.append([len(sub),(time.process_time_ns()-start)/1e6,(time.monotonic_ns()-w0)/1e6])
        records.append(out)
    results=np.concatenate(records)
    scores=[];correct=[]
    for j,k in enumerate((1,4,16)):
        learned=results[:,j]
        route=np.stack([address(a[2:2+L],a[2+L:2+2*L]) for a in learned])
        actual=np.take_along_axis(inputs,route,axis=1)
        exact=np.any(np.all(d4[None]==actual[:,None,:],2),1)
        unique=learned[:,1]==8
        assert np.all(learned[:,1]%8==0)
        costs=[]
        for i,(items,layout) in enumerate(zip(rows,actual)):
            v=x[items[:k]]
            a=energy(v);costs.append(a)
            if i<32:assert energy(v[:,layout])==learned[i,0]
            if exact[i]:
                assert a==learned[i,0]
                held=x[items[16]]
                assert np.any(np.all(held[d4]==held[layout][None],axis=(1,2)))
        assert np.all(np.asarray(costs)>=learned[:,0])
        correct.append(np.stack([exact,unique,np.asarray(costs)==learned[:,0],np.asarray(costs)],1))
        row=dict(task=task,mode=mode,n=n,examples=k,sites=x.shape[1],states=learned[0,-2],pairs=learned[0,-1],
             geometry=100*exact.mean(),strict=100*(exact&unique).mean(),in_optimum=100*np.mean(np.array(costs)==learned[:,0]),
             unique=100*unique.mean(),mean_true=np.mean(costs),mean_min=learned[:,0].mean(),
             joint_cpu_ms=sum(a[1] for a in times)/n,joint_wall_ms=sum(a[2] for a in times)/n)
        scores.append(row)
        print(task,mode,n,k,'geometry',round(row['geometry'],3),'strict',round(row['strict'],3),
              'cpu ms',round(row['joint_cpu_ms'],3),'elapsed',round(time.monotonic()-tic,2),flush=True)
    np.savez_compressed(OUT/f'spatial-{task}-{mode}.npz',rows=rows,permutations=pi,signs=sign,
                        learned=results,verify=np.stack(correct,1),times=np.asarray(times))
    return scores
if __name__=='__main__':
    fn=build()
    check(fn)
    if 'tests' not in sys.argv:
        from run import image_file,patches
        from energy import write
        results=[]
        for task in sys.argv[1:] or ('cifar100','cifar','svhn','fashion'):
            test=cifar100() if task=='cifar100' else patches(image_file(task,'test')[0]).numpy()
            for mode in ('pixel','patch'):
                results.extend(run(fn,task,mode,test))
                write(results,'spatial.csv')
