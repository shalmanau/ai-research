"""Stress the B decision against feasible perturbations of each window query."""
from __future__ import annotations

import ctypes as c
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from direct import paths,groups
from reader import EVENTS,series
from report import write_csv


def decisions(rows,m,h,k):
    lib=c.CDLL(str(Path("robust_native.so").resolve()))
    fn=lib.robust_decisions
    fn.argtypes=[c.c_void_p,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,c.c_void_p]
    fn.restype=c.c_int
    num=len(rows)
    rows=np.ascontiguousarray(rows,dtype=np.int16)
    assert rows.shape==(num,2*(h-k)+1)
    result=np.empty((num,3),dtype=np.int8)
    code=fn(rows.ctypes.data,num,m,h,k,2,result.ctypes.data)
    if code:raise ValueError(code)
    return result


def direct_check():
    rng=np.random.default_rng(57617)
    cases=0
    for h in range(1,10):
        for k in range(1,h+1):
            x=paths(h)
            f,y=groups(x,k)
            b=f["B"].astype(float).T
            a=np.vstack([b,-b])
            for m in (5,13,51):
                sample=rng.integers(len(x),size=(4,m))
                table=np.stack([b[:,indices].sum(axis=1) for indices in sample])
                result=decisions(table,m,h,k)
                for row,codes in zip(table,result,strict=True):
                    for radius,code in enumerate(codes):
                        target=np.r_[row,-row]+radius
                        endpoints=[]
                        for sign in (1.,-1.):
                            fit=linprog(sign*y,A_ub=a,b_ub=target,A_eq=np.ones((1,len(y))),b_eq=[m],
                                        method="highs-ds",options={"threads":1})
                            assert fit.success
                            endpoints.append(y@fit.x)
                        lo,hi=endpoints
                        decision=1 if lo>=m/5-1.e-7 else -1 if hi<m/5-1.e-7 else 0
                        assert decision==code,(h,k,m,row,radius,endpoints,code)
                        cases+=1
    print("full path LP decision pairs verified",cases)


def query(x,k):
    y=np.lib.stride_tricks.sliding_window_view(x,k,axis=-1).all(axis=-1)
    return np.hstack([y.sum(axis=1),(y[:,:,:-1]&y[:,:,1:]).sum(axis=1)])


def full():
    with np.load("cache/check.npz",allow_pickle=False) as rec:
        data,meta=rec["endpoints"],rec["meta"]
    windows=np.vstack([query(item["forecast"],4) for item in series()])
    start=time.process_time()
    codes=decisions(windows,51,20,4)
    print("robust classification CPU s",time.process_time()-start)
    np.testing.assert_array_equal(codes[:,0],np.where(data[:,3]>=10.2,1,np.where(data[:,4]<10.2,-1,0)))
    a=(data[:,1]<10.2)&(data[:,2]>=10.2)
    assert np.all((codes[:,1:]==codes[:,:-1])|(codes[:,1:]==0))
    items=[]
    for j,key in enumerate(["all",*EVENTS]):
        mask=np.ones(len(data),dtype=bool) if j==0 else meta[:,1]==j-1
        for scope,pick in [("all",mask),("A_ambiguous",mask&a)]:
            for d,code in enumerate(codes.T):
                n_low=int((code[pick]==-1).sum())
                n_high=int((code[pick]==1).sum())
                invariant=n_low+n_high
                item=dict(event=key,scope=scope,radius=d,n=int(pick.sum()),low=n_low,high=n_high,
                          invariant=invariant,resolved=invariant/int(pick.sum()),
                          retention=invariant/int(np.sum(codes[pick,0]!=0)))
                items.append(item)
                if scope=="A_ambiguous":print(item)
    write_csv("robust.csv",items)


if __name__=="__main__":
    start=time.process_time()
    direct_check()
    full()
    print("overall CPU s",time.process_time()-start)
