"""Make signed 8-bit matrix columns safe for pairwise U8 x S8 multiply-add with signed 16-bit saturation.

A row permutation is a layout transform, not a change to the quantized weights.
Use only when the packed reduction pairs are adjacent in the input order.
"""
from pathlib import Path
import numpy as np
from ctypes import CDLL,c_int,c_void_p
import tempfile,subprocess
from functools import lru_cache

def library(so=None):
    if so is None:
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'safe.so'
            subprocess.run(['g++','-std=c++17','-O3','-Wall','-shared','-fPIC',str(Path(__file__).with_name('matching.cpp')),'-o',str(out)],check=True)
            return library(out)
    lib=CDLL(str(Path(so).resolve()))
    lib.safe_matching.argtypes=[c_void_p,c_int,c_int,c_void_p,c_void_p]
    lib.safe_matching.restype=c_int
    lib.test_matching.argtypes=[c_void_p,c_int,c_void_p]
    lib.test_matching.restype=c_int
    return lib
@lru_cache(maxsize=1)
def default():
    return library()

def matching(w,lib=None):
    if w.dtype!=np.int8 or w.ndim!=2:raise ValueError('a K by N signed byte matrix is required')
    if lib is None:lib=default()
    n,p=w.shape;w=np.ascontiguousarray(w)
    partner=np.empty(n,np.int32);stats=np.empty(2,np.int64)
    count=int(lib.safe_matching(w.ctypes.data,n,p,partner.ctypes.data,stats.ctypes.data))
    if count<0:raise ValueError('unsupported dimensions')
    ok=partner>=0
    assert (partner[partner[ok]]==np.arange(n)[ok]).all()
    assert count==int((~ok).sum())
    return partner,int(stats[0]),int(stats[1])

def pairs(partner,pad=2):
    if pad%2 or pad<2:raise ValueError('even alignment required')
    n=len(partner)
    x=[m for i,j in enumerate(partner) if j>i for m in (i,int(j))]
    for i in np.flatnonzero(partner<0):x.extend([int(i),-1])
    x+=[-1]*(-len(x)%pad)
    x=np.asarray(x,dtype=np.int64)
    assert np.array_equal(np.sort(x[x>=0]),np.arange(n))
    return x
def matrix(w,perm):
    out=w[perm].copy()
    out[perm<0]=0
    return out
def violations(w):
    """Count adjacent pair/column cells with a realizable overflow, and potential witnesses by sign."""
    m=w.shape[0]//2
    z=w[:2*m:2].astype(np.int16)+w[1:2*m:2]
    return int(np.count_nonzero(z>128)),int(np.count_nonzero(z< -128))
def safe(w,lib=None,pad=2):
    partner,e,i=matching(w,lib)
    x=pairs(partner,pad)
    assert sum(violations(matrix(w,x)))==0
    return x,e,i
def pack(w,cols,lib=None,pad=4):
    if cols is None:cols=w.shape[1]
    result=[]
    for j in range(0,w.shape[1],cols):
        end=min(w.shape[1],j+cols)
        x,e,i=safe(w[:,j:end],lib,pad=pad)
        result.append((j,end,x))
    return result
def weights(net):
    import onnx as o
    ini={z.name:z for z in net.graph.initializer}
    for i,op in enumerate(net.graph.node):
        if op.op_type!='MatMulInteger' or op.input[1] not in ini:continue
        w=o.numpy_helper.to_array(ini[op.input[1]])
        if w.dtype!=np.int8 or w.ndim!=2:continue
        if len(op.input)>3 and op.input[3]:
            if op.input[3] not in ini or np.any(o.numpy_helper.to_array(ini[op.input[3]])!=0):continue
        yield i,op,w

def evaluate(path,libpath=None):
    import time,onnx as o,csv
    model=o.load(str(path));lib=library(libpath)
    rows=[]
    for i,op,w in weights(model):
        print(i,op.name[-41:],w.shape,end=' ',flush=True)
        for block in (None,256,128,64):
            step=block or w.shape[1]
            if block and step>=w.shape[1]:continue
            t=time.perf_counter();e=i0=padded=bad=groups=noperfect=0
            for j in range(0,w.shape[1],step):
                z=w[:,j:j+step];m,e1,i1=safe(z,lib)
                e+=e1;i0+=i1;groups+=1
                padded+=len(m)*z.shape[1]
                noperfect+=int(len(m)>w.shape[0])
            seconds=time.perf_counter()-t
            a,b=violations(w)
            row=dict(node=i,name=op.name,k=w.shape[0],n=w.shape[1],original=w.size,positive=a,negative=b,
                block=block or 0,groups=groups,edges=e,isolated=i0,imperfect=noperfect,
                size=padded,pct=100*(padded/w.size-1),seconds=seconds)
            rows.append(row)
            print('%s:+%.3f%% %.2fs'%(block,row['pct'],seconds),end=' ',flush=True)
        print(flush=True)
    with Path('results/cf-layout.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
if __name__=='__main__':
    import sys
    evaluate(*sys.argv[1:])
