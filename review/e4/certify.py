"""Numerically independent formulations for A, with an exact lower certificate."""
from __future__ import annotations

import ctypes as c
import json
from pathlib import Path
import time

from highspy import Highs,HighsStatus,HighsModelStatus
import numpy as np
from scipy.sparse import csr_matrix

from reader import series


def tables():
    primary=[]
    alternate=[]
    # Construct every pair by direct counting, without subtraction from p.
    def calc(x):
        first=np.concatenate([np.zeros_like(x[:,:,:1]),x[:,:,:-1]],axis=-1).astype(np.int16)
        symbols=2*first+x
        t=np.stack([np.sum(symbols==a,axis=1,dtype=np.int16) for a in range(4)],axis=2)
        assert np.all(t.sum(axis=2)==x.shape[1])
        return t
    for chunk in series():
        primary.append(calc(chunk["forecast"]))
        if len(chunk["alternate"]):
            alternate.append(calc(chunk["alternate"]))
    return np.concatenate(primary+alternate,axis=0)


def lower(t,m,k):
    n,h,_=t.shape
    key=np.ascontiguousarray(np.hstack([t[:,:,1]+t[:,:,3],t[:,1:,3]]),dtype=np.int16)
    so=c.CDLL(str(Path("certificate.so").resolve()))
    fn=so.certify_lower
    fn.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_int,c.c_void_p]
    fn.restype=c.c_int
    out=np.empty(n,dtype=np.int32)
    assert fn(key.ctypes.data,n,m,h,k,out.ctypes.data)==0
    return out


class Marked:
    def __init__(self,h,k,m):
        self.h=h
        self.k=k
        self.m=m
        # First 4h columns give prefix flows by time and transition type.
        n=h-k+1
        size=4*h+n
        matrix=np.zeros((6*h,size))
        matrix[:4*h,:4*h]=np.eye(4*h)
        for t in range(h):
            # Mark i reserves each 11 edge from i+1 up to i+k-1.
            for i in range(max(0,t-k+1),min(n,t)):
                matrix[4*t+3,4*h+i]=1
            r=4*h+2*t
            matrix[r,4*t:4*t+4]=[1,0,1,0]
            matrix[r+1,4*t:4*t+4]=[0,1,0,1]
            if t<h-1:
                matrix[r,4*t+4:4*t+6]=-1
                matrix[r+1,4*t+6:4*t+8]=-1
            if t<n:matrix[r+1,4*h+t]=-1
        self.matrix=matrix
        self.zeros=np.zeros(4*h)
        self.index=np.arange(4*h,dtype=np.int32)
        model=Highs()
        self.model=model
        checked=self.check
        for key,val in (("output_flag",False),("threads",1),("solver","simplex"),("presolve","off"),
                        ("primal_feasibility_tolerance",1.e-9),("dual_feasibility_tolerance",1.e-9)):
            checked(model.setOptionValue(key,val))
        obj=np.zeros(size)
        obj[4*h:]=-1
        checked(model.addCols(size,obj,np.zeros(size),np.full(size,float(m)),0,
                              np.zeros(size+1,dtype=np.int32),np.empty(0,dtype=np.int32),np.empty(0)))
        a=csr_matrix(matrix)
        checked(model.addRows(6*h,np.zeros(6*h),np.zeros(6*h),a.nnz,a.indptr,a.indices,a.data))
        self.residual=0.
        self.iterations=0

    @staticmethod
    def check(code):
        if code!=HighsStatus.kOk:raise RuntimeError(str(code))

    def solve_one(self,row):
        n=4*self.h
        t=row.astype(np.float64).ravel()
        self.check(self.model.changeRowsBounds(n,self.index,self.zeros,t))
        self.check(self.model.run())
        if self.model.getModelStatus()!=HighsModelStatus.kOptimal:
            raise RuntimeError(self.model.modelStatusToString(self.model.getModelStatus()))
        x=np.asarray(self.model.getSolution().col_value)
        balance=self.matrix@x
        residual=max(float(-x.min()),float(x.max()-self.m),float(np.abs(balance[n:]).max()),
                     float(np.max(balance[:n]-t)))
        if residual>1.e-7:raise ValueError(residual)
        self.residual=max(self.residual,residual)
        self.iterations=max(self.iterations,self.model.getInfo().simplex_iteration_count)
        return x[n:].sum()


def main():
    start=time.process_time()
    table=tables()
    # Deduplicate at all four edge counts, ordering independently of p and q.
    distinct,inverse=np.unique(table.reshape(len(table),-1),axis=0,return_inverse=True)
    data=distinct.reshape(len(distinct),20,4)
    with np.load("cache/A.npz",allow_pickle=False) as rec:
        target=np.vstack([rec["a"],rec["alternate"]])
    print("All signatures",len(table),"distinct",len(data),"read CPU s",time.process_time()-start)
    timing={}
    a=time.process_time()
    left=lower(data,51,4)
    timing["difference_s"]=time.process_time()-a
    bad=(left<0)
    print("exact lower exceptional cases",bad.sum(),"CPU s",timing["difference_s"])
    assert not np.any(bad)
    err0=np.abs(left[inverse]-target[:,0])
    print("lower absolute discrepancy",err0.max())
    assert err0.max()<=1.e-7
    a=time.process_time()
    model=Marked(20,4,51)
    right=np.zeros(len(data))
    for j,row in enumerate(data):
        right[j]=model.solve_one(row)
        if (j+1)%10000==0:print("prefix LPs",j+1,"CPU s",time.process_time()-a)
    timing["prefix_s"]=time.process_time()-a
    err1=np.abs(right[inverse]-target[:,1])
    print("upper absolute discrepancy",err1.max())
    assert err1.max()<=1.e-7
    record=dict(records=len(table),distinct=len(data),max_lower_error=float(err0.max()),
                max_upper_error=float(err1.max()),prefix_max_residual=model.residual,
                prefix_max_iterations=model.iterations,unresolved_lower=int(bad.sum()),
                total_s=time.process_time()-start,**timing)
    print(json.dumps(record))
    Path("certify.json").write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
