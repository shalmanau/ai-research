"""Independent unrestricted direct-path LP and decision checks for box.py."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog

from box import reference,sharp
from direct import paths,groups
from reader import series
from robust import decisions,query

rng=np.random.default_rng(57623)


def solve_path(mat,target,lo,hi,m):
    left=np.vstack([mat,-mat])
    rhs=np.r_[hi,-lo]
    pair=[]
    for sign in (1.,-1.):
        result=linprog(sign*target,A_ub=left,b_ub=rhs,A_eq=np.ones((1,len(target))),b_eq=[m],
                       method="highs-ds",options={"threads":1})
        if result.status==2:
            assert not pair
            return None
        if not result.success:raise RuntimeError(result.message)
        pair.append(float(target@result.x))
    return np.asarray(pair)


def direct():
    counts=Counter()
    max_error=0.
    for h in range(1,10):
        for k in range(1,h+1):
            n=h-k+1
            x=paths(h)
            mat,hit=groups(x,k)
            b=mat["B"].T.astype(float)
            for i in range(60):
                m=[1,5,13,51][i%4]
                if i<32:
                    p=b[:,rng.integers(len(x),size=m)].sum(axis=1)
                    if i%2:
                        lo=p-rng.integers(0,m+1,size=len(p))
                        hi=p+rng.integers(0,m+1,size=len(p))
                    else:
                        lo=p-rng.random(len(p))*m
                        hi=p+rng.random(len(p))*m
                elif i<56:
                    lo,hi=np.sort(rng.integers(m+1,size=(2,2*n-1)),axis=0)
                else:
                    lo=np.full(2*n-1,0 if i%2 else m)
                    hi=np.full(2*n-1,m if i>=58 else lo[0])
                args=[lo[:n],hi[:n],lo[n:],hi[n:],k,m]
                exact=solve_path(b,hit,lo,hi,m)
                claimed=sharp(*args)
                ref,ok=reference(*args)
                assert (claimed is not None)==bool(ok)==(exact is not None),(h,k,args,exact,claimed,ref)
                if exact is None:counts["infeasible"]+=1
                else:
                    err=max(np.abs(exact-claimed).max(),np.abs(exact-ref).max())
                    max_error=max(max_error,float(err))
                    assert err<=1.e-6,(h,k,args,exact,claimed,ref)
                    counts["feasible"]+=1
        print("direct box LP horizon",h,dict(counts))
    return dict(counts,max_absolute_error=max_error)


def batched():
    checked=0
    for h in [3,20,50,100]:
        for k in [1,2,min(9,h),h]:
            m=13
            n=h-k+1
            data=rng.integers(2,size=(256,m,h),dtype=np.int16)
            q=query(data,k)
            lo=q-rng.integers(0,m+1,size=q.shape)
            hi=q+rng.integers(0,m+1,size=q.shape)
            params=[lo[:,:n],hi[:,:n],lo[:,n:],hi[:,n:]]
            expected,ok=reference(*params,k,m)
            assert np.all(ok)
            values=np.array([sharp(*row,k,m) for row in zip(*params)])
            np.testing.assert_array_equal(values,expected)
            checked+=len(data)
    return dict(compatible_pairs=checked)


def empirical():
    q=np.vstack([query(item["forecast"],4) for item in series()])
    t=time.process_time()
    graph=decisions(q,51,20,4)
    t1=time.process_time()
    rows=[]
    pairs=0
    detail=[]
    for d in (0,1,2):
        lo=q-d
        hi=q+d
        endpoint,ok=reference(lo[:,:17],hi[:,:17],lo[:,17:],hi[:,17:],4,51)
        assert np.all(ok)
        if d==0:base=endpoint.copy()
        shift_hi=endpoint[:,1]-base[:,1]
        shift_lo=base[:,0]-endpoint[:,0]
        np.testing.assert_array_less(-1,np.minimum(shift_hi,shift_lo))
        assert np.all(endpoint[:,1]>=np.minimum(51,base[:,1]+17*d))
        assert np.all(shift_hi<=33*d) and np.all(shift_lo<=9*d)
        detail.append(dict(radius=d,max_upper_increase=int(shift_hi.max()),max_lower_decrease=int(shift_lo.max())))
        rows.append(np.where(endpoint[:,0]>=10.2,1,np.where(endpoint[:,1]<10.2,-1,0)))
        pairs+=len(q)
    np.testing.assert_array_equal(np.stack(rows,axis=1),graph)
    return dict(pairs=pairs,graph_cpu_s=t1-t,batched_cpu_s=time.process_time()-t1,detail=detail)


if __name__=="__main__":
    start=time.process_time()
    records={}
    for task in (direct,batched,empirical):
        records[task.__name__]=task()
        print(task.__name__,json.dumps(records[task.__name__]))
    records["cpu_s"]=time.process_time()-start
    Path("box.json").write_text(json.dumps(records,indent=2,sort_keys=True)+"\n")
