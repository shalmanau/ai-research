"""High-throughput evaluation with integer member counts and an adjacent-only LP."""
import ctypes as C
from pathlib import Path
from functools import lru_cache

import highspy
import numpy as np
from .bounds import _lp_design
from .minimal import required


def counts(binary):
    """Integer interval counts, taking only an issued binary ensemble as input."""
    n,m,h=binary.shape
    table=np.zeros((n,2,h,h),dtype=np.int32)
    for i in range(h):
        for b in (0,1):
            table[:,b,i,i:]=np.logical_and.accumulate(binary[:,:,i:]==b,axis=2).sum(axis=1)
    return table


@lru_cache(None)
def compiled():
    ptr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    func=C.CDLL(str(Path('local/weather_flow.so').resolve())).compute
    func.argtypes=[C.c_int,C.c_int,C.c_int,C.c_int,ptr,ptr]
    func.restype=C.c_int
    return func


def run_flow(q,m,k):
    n,_,h,_=q.shape
    assert q.shape==(n,2,h,h) and q.dtype==np.int32
    labels='lo hi cap_lo cap_hi cap1_lo cap1_hi fixed fixed_trim active active_trim first window clique packing expected action basic extra'.split()
    output=np.zeros((n,len(labels)),dtype=np.int32)
    rc=compiled()(n,h,m,k,np.ascontiguousarray(q),output)
    if rc!=0:raise ValueError(('integer flow validation failed',rc))
    data=dict(zip(labels,output.T))
    assert np.all(data['fixed']==np.triu(required(h,k),1).any(axis=0).sum())
    for col in labels[:6]+labels[11:15]:
        data[col]=data[col]/m
    return data


class PairLP:
    """Two persistent bases for LPs with common constraints and varying RHS."""
    def __init__(self,h,k):
        self.h=h;self.k=k
        a,c=_lp_design(h,k)
        self.n=len(c);self.r=a.shape[0]
        self.indices=np.arange(self.r,dtype=np.int32)
        self.solvers=[]
        for sign in [1,-1]:
            solver=highspy.Highs()
            for opt,value in [('output_flag',False),('threads',1),('solver','simplex'),
                              ('primal_feasibility_tolerance',1e-9),
                              ('dual_feasibility_tolerance',1e-9)]:
                self._ok(solver.setOptionValue(opt,value))
            self._ok(solver.addCols(self.n,c*sign,np.zeros(self.n),np.full(self.n,highspy.kHighsInf),
                                     0,np.zeros(self.n+1,dtype=np.int32),
                                     np.array([],dtype=np.int32),np.array([],dtype=float)))
            self._ok(solver.addRows(self.r,np.zeros(self.r),np.zeros(self.r),a.nnz,a.indptr,a.indices,a.data))
            self.solvers.append(solver)

    @staticmethod
    def _ok(status):
        if status!=highspy.HighsStatus.kOk:raise RuntimeError(str(status))

    def solve(self,rhs):
        bounds=[]
        for sign,solver in zip([1,-1],self.solvers):
            self._ok(solver.changeRowsBounds(self.r,self.indices,rhs,rhs))
            self._ok(solver.run())
            if solver.getModelStatus()!=highspy.HighsModelStatus.kOptimal:
                raise RuntimeError(solver.modelStatusToString(solver.getModelStatus()))
            bounds.append(sign*solver.getObjectiveValue())
        return bounds

    def apply(self,q,m):
        h=self.h;k=self.k
        # Work only in singleton + adjacent 11 coordinates including for shortcuts.
        p=np.diagonal(q[:,1],axis1=-2,axis2=-1)
        pair=np.diagonal(q[:,1],axis1=-2,axis2=-1,offset=1)
        poss=np.lib.stride_tricks.sliding_window_view(pair,k-1,axis=1).min(-1).max(-1)
        certain=np.lib.stride_tricks.sliding_window_view(p,k,axis=1).min(-1).max(-1)
        needed=(poss>0)&(certain<m)
        out=np.zeros((len(q),2))
        out[certain==m]=1
        if not needed.any():return out
        signature,inv=np.unique(np.c_[p[needed],pair[needed]],axis=0,return_inverse=True)
        rhs=np.zeros((len(signature),self.r),dtype=float)
        rhs[:,0]=m-signature[:,0]
        rhs[:,1]=signature[:,0]
        rhs[:,-2*(h-1)::2]=signature[:,1:h]
        rhs[:,-2*(h-1)+1::2]=signature[:,h:]
        results=np.array([self.solve(y) for y in rhs])/m
        out[needed]=results[inv]
        return np.clip(out,0.,1.)

