"""Compare four cheaper search procedures at identical geometry and calibration budget."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,sys,ctypes,time,subprocess
import numpy as np
from spatial import ROOT,OUT,cifar100,energy,symmetries
from spatial_audit import compare,binomial
from arrange import make_address
from photo import index,format_values
from run import patches,image_file
from energy import write
SOURCE=ROOT/'classify/greedy.cpp'
LIB=ROOT/'cache/classify/greedy.so'
METHODS=('xor_morton','xor_levels','greedy','beam4')
def build():
    if not LIB.exists() or LIB.stat().st_mtime<SOURCE.stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(SOURCE),'-o',str(LIB)],check=True)
    lib=ctypes.CDLL(str(LIB));fn=lib.greedy
    fn.restype=ctypes.c_int
    fn.argtypes=[ctypes.c_int]*5+[np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')]
    return fn
def evaluate(fn,x,method,padded):
    b,k,n,c=x.shape
    L=n.bit_length()-1;assert k==16 and n==1<<L
    values=np.ascontiguousarray(x.transpose(0,2,1,3))
    out=np.empty((b,3,2+2*L),np.int64)
    assert fn(L,c,b,method,int(padded),values,out)==0
    return out
def one(fn,task,mode,raw,rng):
    padded=task=='fashion';kind='boundary' if padded else 'spatial'
    with np.load(OUT/f'{kind}-{task}-{mode}.npz') as prev:
        rows,pi,sign,dp=[prev[k] for k in ('rows','permutations','signs','learned')]
    x=format_values(raw,mode);n=len(rows);L=pi.shape[1]
    incoming=np.stack([index(a,s) for a,s in zip(pi,sign)])
    d4=symmetries(L//2)
    answers={};stats=[]
    def exact(routes):
        grid=make_address(routes[:,2:2+L],routes[:,2+L:2+2*L])
        actual=np.take_along_axis(incoming,grid,axis=1)
        return actual,(actual[:,None,:]==d4[None]).all(2).any(1)
    for j,key in enumerate(METHODS):
        elapsed=0.;logs=[]
        for start in range(0,n,32):
            sub=slice(start,start+32)
            features=np.take_along_axis(x[rows[sub,:16]],incoming[sub,None,:,None],axis=2)
            tic=time.process_time_ns()
            logs.append(evaluate(fn,features,j,padded))
            elapsed+=(time.process_time_ns()-tic)/1.e6
        table=np.concatenate(logs)
        assert np.all(table[:,:,0]>=dp[:,:,0])
        assert (np.sort(table[:,:,2:2+L],-1)==np.arange(L)).all()
        assert np.isin(table[:,:,2+L:],(0,1)).all()
        if j==1:assert np.all(table[:,:,0]<=answers['xor_morton'][:,:,0])
        answers[key]=table
        for h,k in enumerate((1,4,16)):
            actual,correct=exact(table[:,h])
            _,gold=exact(dp[:,h])
            for i in range(0,n,33):
                assert energy(x[rows[i,:k]][:,actual[i]],padded)==table[i,h,0]
            vals=binomial(correct)
            row=dict(task=task,mode=mode,examples=k,method=key,**vals,dp_pct=gold.mean()*100,
                     same_energy_pct=np.mean(table[:,h,0]==dp[:,h,0])*100,
                     cost_relative_pct=100*np.mean((table[:,h,0]-dp[:,h,0])/np.maximum(dp[:,h,0],1)),
                     mean_pairs=table[:,h,1].mean(),cpu_ms_joint=elapsed/n,**{f'dp_{s}':v for s,v in compare(gold,correct,rng).items()})
            stats.append(row)
        print(task,mode,key,'geometry',*(round(s['estimate'],2) for s in stats[-3:]),
              'CPU joint ms',round(elapsed/n,2),flush=True)
    np.savez_compressed(OUT/f'greedy-{task}-{mode}.npz',**answers)
    return stats
if __name__=='__main__':
    fn=build()
    rng=np.random.default_rng(815032)
    records=[]
    for task in sys.argv[1:] or ('cifar100','cifar','svhn','fashion'):
        x=cifar100() if task=='cifar100' else patches(image_file(task,'test')[0]).numpy()
        for mode in ('pixel','patch'):
            records.extend(one(fn,task,mode,x,rng))
            write(records,'greedy.csv')
