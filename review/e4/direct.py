"""Falsification using direct distributions over binary strings, with no age-flow variables."""
from __future__ import annotations

import itertools
from collections import Counter
import json
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import csc_matrix

from adjacent import Program,signature
from run_flow import bounds
from reader import series

warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)
rng=np.random.default_rng(57613)


def paths(h):
    return ((np.arange(1<<h,dtype=np.uint32)[:,None]>>np.arange(h))&1).astype(np.uint8)


def groups(x,k):
    n,h=x.shape
    terms={}
    for b in (0,1):
        for length in range(1,h+1):
            values=np.lib.stride_tricks.sliding_window_view(x,length,axis=1)
            terms[b,length]=np.all(values==b,axis=-1).astype(np.uint8)
    def f(keys):
        return np.hstack([terms[key] for key in keys if key in terms])
    return {"A":f([(1,1),(1,2)]),"B":f([(1,k),(1,k+1)]),
            "long":f([(1,j) for j in range(k,h+1)]),"C":f(sorted(terms)),
            "ones":f([(1,j) for j in range(1,h+1)])},terms[1,k].any(axis=1).astype(np.float64)


class Direct:
    def __init__(self,features,objective):
        self.A=csc_matrix(np.vstack([np.ones(len(features)),features.T]))
        self.c=objective.astype(np.float64)
        self.checked=0
        self.residual=0.

    def solve(self,rhs,m=1.):
        b=np.r_[m,rhs].astype(np.float64)
        values=[]
        for sign in (1.,-1.):
            res=linprog(sign*self.c,A_eq=self.A,b_eq=b,bounds=(0,None),method="highs-ds",
                        options={"threads":1,"primal_feasibility_tolerance":1.e-9,
                                 "dual_feasibility_tolerance":1.e-9})
            if not res.success:raise RuntimeError(res.message)
            violation=max(float(-res.x.min()),float(np.abs(self.A@res.x-b).max()))
            self.residual=max(self.residual,violation)
            assert violation<1.e-6
            self.checked+=1
            values.append(float(self.c@res.x))
        return np.array(values)


def small():
    counts=Counter()
    residual=0.
    for h in range(1,11):
        possibilities=paths(h)
        for k in range(1,h+1):
            feats,goal=groups(possibilities,k)
            if h<=5 or (h,k)==(6,4):
                identifiers=np.array(list(itertools.combinations_with_replacement(range(len(possibilities)),2)))
            else:
                identifiers=rng.integers(len(possibilities),size=(12,13))
            data=possibilities[identifiers]
            m=data.shape[1]
            a=Program(h,k,m).solve(signature(data))
            out=bounds(data,k)
            np.testing.assert_array_equal(out[:,0],np.sum(goal[identifiers],axis=1))
            for method,expected in (("A",a),("B",out[:,1:3]),("long",out[:,1:3]),("C",out[:,3:5])):
                p=Direct(feats[method],goal)
                rhs=np.sum(feats[method][identifiers],axis=1)
                # Duplicate RHS can be solved once, but check every labeled case.
                distinct,inverse=np.unique(rhs,axis=0,return_inverse=True)
                values=np.stack([p.solve(row,m) for row in distinct])[inverse]
                np.testing.assert_allclose(values,expected,rtol=0.,atol=1.e-7)
                counts[method+"_endpoint_pairs"]+=len(expected)
                counts["LP_solves"]+=p.checked
                residual=max(residual,p.residual)
            counts["horizon_threshold_cases"]+=1
        print("verified unrestricted full-path small cases through horizon",h,"LPs",counts["LP_solves"])
    return dict(**counts,max_residual=residual)


def empirical_sample():
    with np.load("cache/check.npz",allow_pickle=False) as rec:
        truth=rec["endpoints"]
    take=np.arange(len(truth))
    def ambiguous(x):return (x[:,0]<10.2)&(x[:,1]>=10.2)
    a=ambiguous(truth[:,1:3])
    b=ambiguous(truth[:,3:5])
    c=ambiguous(truth[:,5:7])
    forced=take[a&b&~c]
    # Include every empirical disagreement and a random sample from each remaining class.
    all_idx=np.unique(np.r_[forced,*(rng.choice(take[g],size=80,replace=False) for g in
                                     (a&~b,a&c,~a))])
    data=[]
    start=0
    for part in series():
        n=len(part["forecast"])
        ii=all_idx[(all_idx>=start)&(all_idx<start+n)]-start
        if ii.size:data.append(part["forecast"][ii])
        start+=n
    x=np.vstack(data)
    expected=truth[all_idx]
    obs=expected[:,0].astype(int)
    np.testing.assert_array_equal(bounds(x,4)[:,0],obs)
    return x,expected,np.isin(all_idx,forced)


def exhaustive_y(x):
    # Every full trajectory is scanned once to collect the complete support of
    # length-four-window indicators. No cooldown theorem is used to delete rows.
    h=20
    k=4
    powers=1<<np.arange(h-k+1,dtype=np.uint32)
    coverage=np.zeros(1<<(h-k+1),dtype=bool)
    for begin in range(0,1<<h,1<<15):
        ar=np.arange(begin,begin+(1<<15),dtype=np.uint32)
        words=(ar&(ar>>1)&(ar>>2)&(ar>>3))
        coverage[words]=True
    ids=np.flatnonzero(coverage)
    y=((ids[:,None]&powers[None,:])>0).astype(np.uint8)
    indicator=np.lib.stride_tricks.sliding_window_view(x,k,axis=-1).all(axis=-1)
    target=indicator.reshape(-1,h-k+1)
    target_keys=target.astype(np.uint32)@powers
    assert np.all(coverage[target_keys])
    rows=np.searchsorted(ids,target_keys).reshape(len(x),x.shape[1])
    return y,rows


def support_c(x):
    # Any path carrying positive probability must use only observed maximal runs.
    # Enumerate exactly those paths to test C independently from the flow solver.
    h=x.shape[1]
    successors={}
    for path in x:
        borders=np.r_[0,np.flatnonzero(np.diff(path)!=0)+1,h]
        for i,j in zip(borders[:-1],borders[1:],strict=True):
            successors.setdefault((int(i),int(path[i])),set()).add(int(j))
    def walk(i,b,prefix):
        for j in successors.get((i,b),set()):
            seq=prefix+[b]*(j-i)
            if j==h:yield seq
            else:yield from walk(j,1-b,seq)
    return np.asarray(list(itertools.chain(walk(0,0,[]),walk(0,1,[]))),dtype=np.uint8)


def empirical():
    x,y0,forced=empirical_sample()
    y,rows=exhaustive_y(x)
    print("full horizon",len(x),"cases, including all",forced.sum(),"extra C decisions,",len(y),"Y patterns")
    count=0
    residual=0.
    target=(y.sum(axis=1)>0).astype(float)
    features=[np.lib.stride_tricks.sliding_window_view(y,j,axis=1).all(axis=-1).astype(np.uint8)
              for j in range(1,y.shape[1]+1)]
    for key,mat in (("B",np.hstack(features[:2])),("long",np.hstack(features))):
        program=Direct(mat,target)
        for indices,expected in zip(rows,y0,strict=True):
            result=program.solve(mat[indices].sum(axis=0),51)
            np.testing.assert_allclose(result,expected[3:5],rtol=0,atol=1.e-7)
        count+=program.checked
        residual=max(residual,program.residual)
        print("full-horizon direct",key,"LPs passed",program.checked)
    sizes=[]
    c_checked=0
    c_extra=0
    for paths0,expected,is_extra in zip(x,y0,forced,strict=True):
        supported=support_c(paths0)
        sizes.append(len(supported))
        if len(supported)>12000:continue
        f,g=groups(supported,4)
        rhs,_=groups(paths0,4)
        program=Direct(f["C"],g)
        result=program.solve(rhs["C"].sum(axis=0),51)
        np.testing.assert_allclose(result,expected[5:7],rtol=0,atol=1.e-7)
        residual=max(residual,program.residual)
        count+=program.checked
        c_checked+=1
        c_extra+=int(is_extra)
    return dict(total_cases=len(x),all_x_scanned=1<<20,unique_y=len(y),B_pairs=len(x),
                long_pairs=len(x),C_pairs=c_checked,forced_C_cases=int(forced.sum()),
                forced_C_checked=c_extra,max_C_path_count=max(sizes),LP_solves=count,max_residual=residual)


def counterexamples():
    cases={
        "short_one_constraints":(2,["110100","001011"]),
        "all_zero_intervals":(2,["11011","00000"]),
        "A_stronger_upper":(4,["111101111","000010000"]),
        "A_stronger_lower":(4,["1111010000","0000101111"]),
    }
    out={}
    for name,(k,texts) in cases.items():
        data=np.asarray([[int(b) for b in s] for s in texts],dtype=np.uint8)
        x=paths(data.shape[1])
        features,target=groups(x,k)
        constraints,_=groups(data,k)
        result={key:(Direct(features[key],target).solve(mat.mean(axis=0))).tolist()
                for key,mat in constraints.items()}
        out[name]=dict(k=k,examples=texts,**result)
    assert out["short_one_constraints"]["ones"][0]>out["short_one_constraints"]["B"][0]
    assert out["all_zero_intervals"]["C"][1]<out["all_zero_intervals"]["ones"][1]
    assert out["A_stronger_upper"]["A"][1]<out["A_stronger_upper"]["B"][1]
    assert out["A_stronger_lower"]["A"][0]>out["A_stronger_lower"]["B"][0]
    return out


if __name__=="__main__":
    start=time.process_time()
    results={}
    for name,fn in (("counterexamples",counterexamples),("small",small),("empirical",empirical)):
        results[name]=fn()
        print(name,json.dumps(results[name],sort_keys=True))
    results["seconds"]=time.process_time()-start
    Path("direct.json").write_text(json.dumps(results,indent=2,sort_keys=True)+"\n")
