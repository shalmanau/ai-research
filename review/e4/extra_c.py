"""Complete the 303 direct C LP checks using sparse positive-run constraints."""
from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

import direct


def reconstructions(x):
    # All supported paths with run IDs. The ordering is independent of the
    # maxflow implementation. Charge each maximal run once per path.
    h=x.shape[1]
    observed=Counter()
    for seq in x:
        ends=np.flatnonzero(seq[:-1]!=seq[1:])+1
        for i,j in zip([0,*ends],[*ends,h],strict=True):
            observed[(int(i),int(j),int(seq[i]))]+=1
    choices={}
    for idx,(i,j,b) in enumerate(observed):
        choices.setdefault((i,b),[]).append((idx,j,b==1 and j-i>=4))
    ways=Counter({(h,0):1,(h,1):1})
    for i in reversed(range(h)):
        for b in (0,1):
            ways[i,b]=sum(ways[j,1-b] for _,j,_ in choices.get((i,b),[]))
    n=ways[0,0]+ways[0,1]
    if n<=12000:return None
    potential=np.empty(n*h,dtype=np.int32)
    pointer=np.zeros(n+1,dtype=np.int32)
    target=np.empty(n,dtype=float)
    current=[0]*h
    counter=0
    def visit(i,b,hit,depth):
        nonlocal counter
        if i==h:
            start=pointer[counter]
            potential[start:start+depth]=current[:depth]
            pointer[counter+1]=start+depth
            target[counter]=hit
            counter+=1
        else:
            for index,j,mark in choices.get((i,b),[]):
                current[depth]=index
                visit(j,1-b,hit or mark,depth+1)
    for b in (0,1):visit(0,b,False,0)
    assert counter==n
    constraints=csc_matrix((np.ones(pointer[-1]),potential[:pointer[-1]],pointer),shape=(len(observed),n))
    return constraints,np.asarray(list(observed.values()),float),target


def main():
    # Advance the deterministic RNG through exactly the same random draws as
    # direct.small so the selected rows are identical.
    for h in range(1,11):
        for k in range(1,h+1):
            if h<=5 or (h,k)==(6,4):continue
            direct.rng.integers(1<<h,size=(12,13))
    data,truth,forced=direct.empirical_sample()
    rec=[]
    start=time.process_time()
    for i in np.argsort(~forced,kind="stable"):
        pack=reconstructions(data[i])
        if pack is None:continue
        mat,b,g=pack
        values=[]
        violation=0.
        for sign in (1.,-1.):
            r=linprog(sign*g,A_eq=mat,b_eq=b,bounds=(0,None),method="highs-ds",
                      options={"threads":1,"presolve":False,"primal_feasibility_tolerance":1.e-8,
                               "dual_feasibility_tolerance":1.e-8})
            if not r.success:raise RuntimeError(r.message)
            violation=max(violation,float(-r.x.min()),float(np.abs(mat@r.x-b).max()),
                          abs(float(r.x.sum())-51))
            values.append(float(g@r.x))
        assert violation<1.e-6
        err=float(np.abs(np.asarray(values)-truth[i,5:7]).max())
        assert err<1.e-6
        rec.append(dict(paths=len(g),extra=bool(forced[i]),error=err,residual=violation))
        if len(rec)%5==0:print("large C pairs",len(rec),"max paths",max(r["paths"] for r in rec),"CPU s",time.process_time()-start)
    expected=json.loads(Path("direct.json").read_text())["empirical"]
    assert len(rec)+expected["C_pairs"]==len(data)
    assert sum(r["extra"] for r in rec)+expected["forced_C_checked"]==forced.sum()
    result=dict(additional_pairs=len(rec),additional_forced=sum(r["extra"] for r in rec),
                total_verified_C=len(data),total_verified_C_extra=int(forced.sum()),
                max_paths=max(r["paths"] for r in rec),max_residual=max(r["residual"] for r in rec),
                max_error=max(r["error"] for r in rec),cpu_s=time.process_time()-start)
    print(json.dumps(result))
    Path("extra_c.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
