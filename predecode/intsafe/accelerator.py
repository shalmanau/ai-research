"""Causal per-call AVX2 packing benchmark and exact byte re-encoding for S8 weights."""
from intsafe.packing import library,pairs,matching,matrix,violations
from pathlib import Path
import numpy as np
from ctypes import c_void_p as P,c_int as I
from functools import lru_cache
import subprocess,tempfile,time,platform

@lru_cache(maxsize=2)
def compiled(so=None):
    if 'avx2' not in Path('/proc/cpuinfo').read_text().split('\n\n')[0].lower().split():
        raise OSError('AVX2 needed')
    if so is None:
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'kern.so'
            subprocess.run(['g++','-std=c++17','-O3','-mavx2','-Wall','-Wextra','-fno-strict-aliasing',
                '-shared','-fPIC',str(Path(__file__).with_name('avx2.cpp')),'-o',str(out)],check=True)
            return compiled(str(out))
    lib=library(so)
    lib.safe_reflected.argtypes=[P,I,I,P,P,P]
    lib.safe_reflected.restype=I
    lib.int8_gemm.argtypes=[P,I,I,I,P,I,P,P,P,P,P,P,I,P,P,I,I]
    lib.int8_gemm.restype=I
    return lib
def data(x):return x.ctypes.data

def oriented(w,lib):
    w=np.ascontiguousarray(w)
    k,n=w.shape
    if w.dtype!=np.int8:raise ValueError('signed bytes only')
    mate=np.empty(k,np.int32);stats=np.empty(2,np.int64);flag=np.zeros(k,np.uint8)
    count=int(lib.safe_reflected(data(w),k,n,data(mate),data(stats),data(flag)))
    if count<0:raise ValueError('unsupported dimensions')
    ok=mate>=0
    assert (mate[mate[ok]]==np.arange(k)[ok]).all()
    assert count==int((~ok).sum())
    assert not np.any(w[flag>0]==-128)
    return mate,flag,*map(int,stats)

def tile(w,mode,lib):
    k,n=w.shape
    if mode=='direct':
        if k%4:raise ValueError('ordinary direct baseline needs K divisible by 4')
        mate=np.arange(k,dtype=np.int32)^1
        flag=np.zeros(k,np.uint8);edges=alone=-1
    elif mode=='safe':
        mate,edges,alone=matching(w,lib)
        flag=np.zeros(k,np.uint8)
    elif mode=='reflect':mate,flag,edges,alone=oriented(w,lib)
    else:raise KeyError(mode)
    idx=pairs(mate,pad=4)
    if mode=='direct':assert np.array_equal(idx,np.arange(k))
    seen=idx>=0
    y=matrix(w,idx)
    mask=np.where(seen,flag[idx],0).astype(np.uint8)
    y[mask>0]*=-1
    if mode!='direct':assert sum(violations(y))==0
    base=w.sum(0,dtype=np.int32)
    adjust=255*w[flag>0].sum(0,dtype=np.int32)
    padded=(-n)%16
    if padded:
        y=np.pad(y,((0,0),(0,padded)))
        adjust=np.pad(adjust,(0,padded))
        base=np.pad(base,(0,padded))
    # Panels of 16 columns. Each block contains 16 adjacent tuples of four reduction bytes.
    panel=y.reshape(len(idx)//4,4,-1,16).transpose(2,0,3,1).copy()
    desc=dict(k=k,n=n,edges=edges,isolated=alone,flips=int(flag.sum()),extra=int((mate<0).sum()),
              padded=len(idx)-k)
    return (len(idx),idx.clip(min=0).astype(np.int32),mask*255,panel.reshape(-1),adjust,base),desc

class Packed:
    def __init__(self,w,mode='safe',block=128,lib=None):
        """Read-only prepacked weights, one reusable workspace. Not safe to call concurrently."""
        lib=compiled() if lib is None else lib
        if w.dtype!=np.int8 or w.ndim!=2:raise ValueError('weights must be K by N signed bytes')
        k,n=w.shape
        if block%16 or not 16<=block<=16384 or k<1 or k>16384 or not 1<=n<=65536:raise ValueError('shape or tile unsupported')
        start=time.perf_counter()
        self.k,self.n,self.block=k,n,block
        self.mode=mode;self.lib=lib;self.handle=lib.int8_gemm
        self.numeric=('direct','safe','reflect','shift','split').index(mode)
        self.tiles=[];parts=[]
        for j in range(0,n,block):
            arrays,desc=tile(w[:,j:j+block],'direct' if self.numeric>=3 else mode,lib)
            self.tiles.append(desc);parts.append(arrays)
        self.lengths=np.array([v[0] for v in parts],np.int32)
        self.layout=tuple([self.lengths]+[np.concatenate([v[i] for v in parts]) for i in range(1,6)])
        assert [x.dtype for x in self.layout]==[np.int32,np.int32,np.uint8,np.int8,np.int32,np.int32]
        self.ptr=tuple(map(data,self.layout))
        self.temp=np.empty(5*int(self.lengths.max()),np.uint8)
        self.offset=np.empty(block,np.int32)
        self.scratch=(data(self.temp),data(self.offset))
        self.bytes=sum(y.nbytes for y in self.layout)
        self.seconds=time.perf_counter()-start
        self.stats=dict(bytes=self.bytes,weight_bytes=self.layout[3].size,original=w.size,seconds=self.seconds,
                       extra=sum(t['extra']*t['n'] for t in self.tiles),
                       padded=sum(t['padded']*t['n'] for t in self.tiles),
                       flips=sum(t['flips'] for t in self.tiles),groups=len(self.tiles))
    def __call__(self,a,zero=0,mr=4):
        if a.dtype!=np.uint8 or a.ndim!=2 or a.shape[1]!=self.k:raise ValueError('expected M by K uint8')
        if not 0<=zero<=255 or not 1<=mr<=5 or not 1<=len(a)<=16384:raise ValueError('bad activation offset, unroll or batch')
        z=np.ascontiguousarray(a)
        c=np.empty((len(a),self.n),dtype=np.int32)
        code=self.handle(data(z),len(z),self.k,self.n,data(c),self.block,*self.ptr,
                         int(zero),*self.scratch,self.numeric,int(mr))
        if code:raise RuntimeError('invalid native invocation')
        return c
