"""Sharp bounds for runs with fixed one-step transition tables.

The variables are unhit probability mass entering ages 1..k. Reaching k is a
first hit. We use counts rather than probabilities to avoid scaling issues.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time

from highspy import Highs,HighsStatus,HighsModelStatus
import numpy as np
from scipy.sparse import csr_matrix

TOL=1.e-7


def signature(x):
    p=x.sum(axis=-2,dtype=np.int16)
    q=np.sum(x[...,:-1]&x[...,1:],axis=-2,dtype=np.int16)
    return np.concatenate([p,q],axis=-1)


def must(code):
    if code!=HighsStatus.kOk:raise RuntimeError(str(code))


class Program:
    def __init__(self,h,k,m):
        self.h=h
        self.k=k
        self.m=m
        # The first time point follows an all-zero synthetic state.
        self.offset=[(t,j) for t in range(h) for j in range(1,min(k,t+1)+1)]
        index={z:i for i,z in enumerate(self.offset)}
        size=len(index)
        eye=np.eye(size,dtype=float)
        none=np.zeros(size)
        def x(t,j):
            idx=index.get((t,j))
            return none if idx is None else eye[idx]

        constraints=[]
        rows=[]
        cumulative=np.zeros(size)
        for t in range(h):
            previous=sum((x(t-1,j) for j in range(1,k)),start=none)
            extensions=sum((x(t,j) for j in range(2,k+1)),start=none)
            # Four transition rows. Dynamic upper/lower bounds are set below.
            rows.extend([x(t,1),cumulative+previous+x(t,1),extensions,previous-extensions])
            for j in range(2,min(k,t+1)+1):
                constraints.append(x(t,j)-x(t-1,j-1))
            cumulative=cumulative+x(t,k)
        self.matrix=np.stack(rows+constraints)
        self.sparse=csr_matrix(self.matrix)
        self.goal=cumulative
        self.changed=np.arange(4*h,dtype=np.int32)
        self.models=[self.setup(direction) for direction in (1.,-1.)]
        self.max_residual=0.
        self.max_iterations=0
        self.num_solves=0

    def setup(self,direction):
        mdl=Highs()
        for name,value in (("output_flag",False),("threads",1),("solver","simplex"),("presolve","off"),
                           ("primal_feasibility_tolerance",1.e-9),("dual_feasibility_tolerance",1.e-9)):
            must(mdl.setOptionValue(name,value))
        a=self.sparse
        r,c=a.shape
        must(mdl.addCols(c,direction*self.goal,np.zeros(c),np.full(c,self.m,dtype=float),0,
                         np.zeros(c+1,dtype=np.int32),np.empty(0,dtype=np.int32),np.empty(0)))
        must(mdl.addRows(r,np.full(r,-np.inf),np.zeros(r),a.nnz,a.indptr,a.indices,a.data))
        return mdl

    def bounds(self,table):
        # Rows per time point: 01, complement of 00, 11, 10.
        h=self.h
        p=table[:,:h].astype(np.float64)
        previous=np.zeros_like(p)
        previous[:,1:]=p[:,:-1]
        q=np.zeros_like(p)
        q[:,1:]=table[:,h:]
        assert np.min(p-q)>=0 and np.min(previous-q)>=0 and np.max(previous+p-q)<=self.m
        lb=np.zeros((len(p),h*4),dtype=np.float64)
        ub=np.empty_like(lb)
        ub[:,0::4]=p-q
        lb[:,1::4]=previous+p-q
        ub[:,1::4]=self.m
        ub[:,2::4]=q
        ub[:,3::4]=previous-q
        return lb,ub

    def solve_one(self,lower,upper):
        n=len(lower)
        results=[]
        for mdl in self.models:
            must(mdl.changeRowsBounds(n,self.changed,lower,upper))
            must(mdl.run())
            if mdl.getModelStatus()!=HighsModelStatus.kOptimal:
                raise RuntimeError(mdl.modelStatusToString(mdl.getModelStatus()))
            solution=np.asarray(mdl.getSolution().col_value)
            evaluated=self.matrix@solution
            residual=max(float(-np.min(solution)),float(np.max(solution)-self.m),
                         float(np.max(lower-evaluated[:n])),float(np.max(evaluated[:n]-upper)),
                         float(np.max(evaluated[n:],initial=0)))
            if residual>TOL:raise ValueError(("primal infeasible",residual))
            self.max_residual=max(self.max_residual,residual)
            self.max_iterations=max(self.max_iterations,mdl.getInfo().simplex_iteration_count)
            self.num_solves+=1
            results.append(float(self.goal@solution))
        if results[0]>results[1]+TOL:raise AssertionError(results)
        return results

    def solve(self,signature_table,verbose=False):
        data,inv=np.unique(signature_table,axis=0,return_inverse=True)
        if verbose:print("Distinct adjacent signatures",len(data),"of",len(inv))
        start=time.process_time()
        out=np.zeros((len(data),2))
        for i in range(0,len(data),2000):
            lower,upper=self.bounds(data[i:i+2000])
            for offset,(lo,hi) in enumerate(zip(lower,upper,strict=True)):
                out[i+offset]=self.solve_one(lo,hi)
            if verbose and i%10000==0:
                print("signature rows solved",i+len(lower),"CPU s",round(time.process_time()-start,3))
        if verbose:
            print("LPs",self.num_solves,"max primal violation",self.max_residual,
                  "maximum iterations",self.max_iterations,"CPU seconds",round(time.process_time()-start,3))
        return out[inv]


def run(root):
    from reader import series
    chunks=[]
    alt=[]
    for group in series(root):
        chunks.append(signature(group["forecast"]))
        if len(group["alternate"]):
            alt.append(signature(group["alternate"].astype(np.uint8)))
    table=np.vstack(chunks)
    other=np.vstack(alt) if alt else table[:0]
    digest=hashlib.sha256(table.tobytes()+other.tobytes()).hexdigest()
    print("signature digest",digest)
    program=Program(20,4,51)
    values=program.solve(np.vstack([table,other]),verbose=True)
    print("distance to nearest integer maximum",np.abs(values-np.rint(values)).max())
    folder=Path("cache")
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/"A.npz",a=values[:len(table)],alternate=values[len(table):],digest=digest)


if __name__=="__main__":
    from reader import ROOT
    run(ROOT)
