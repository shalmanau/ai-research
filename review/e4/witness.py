"""Construct an equal-weight ensemble hitting an arbitrary feasible integer risk.

This certifying extractor uses Bellman-Ford, not the linear-time endpoint
algorithm. Inputs are exact integer counts. Only synthetic ensembles are returned.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import numpy as np

from box import sharp


def realize(w0,w1,v0,v1,k,m,target):
    n=len(w0)
    if not 0<=target<=m:return None
    if not (n>0 and len(w1)==n and len(v0)==len(v1)==n-1 and m>0 and k>0):
        raise ValueError("Invalid input shape")
    # Variables [S_0,...,S_{n-1},E_0,...,E_{n-1}]. Potentials are normalized
    # only when extracting query values, which are always differences.
    arcs=[]
    for i in range(n):
        arcs.extend([(n+i,i,min(m,int(w1[i]))),(i,n+i,-max(0,int(w0[i]))),
                     (n+max(0,i-k),i,target)])
        if i>0:
            arcs.extend([(n+i,i-1,min(m,int(v1[i-1]))),(i-1,n+i,-max(0,int(v0[i-1]))),
                         (i,i-1,0),(n+i,n+i-1,0)])
    arcs.append((n-1,n,-target))
    x=[0]*(2*n)
    for it in range(2*n):
        changed=False
        for a,b,weight in arcs:
            if x[b]>x[a]+weight:
                x[b]=x[a]+weight
                changed=True
        if not changed:break
    else:return None
    w=[x[i]-x[n+i] for i in range(n)]
    v=[x[i]-x[n+i+1] for i in range(n-1)]
    # Only the first target members can be touched. Fresh members come first.
    y=np.zeros((m,n),dtype=np.int8)
    last=[-k-1]*target
    fresh=0
    active=[]
    for i in range(n):
        keep=v[i-1] if i else 0
        active=active[:keep]
        need=w[i]-keep
        take=min(target-fresh,need)
        active.extend(range(fresh,fresh+take))
        fresh+=take
        need-=take
        if need:
            eligible=[j for j in range(target) if last[j]<i-k]
            assert fresh==target and len(eligible)>=need
            active.extend(eligible[:need])
        assert len(active)==w[i] and len(set(active))==w[i]
        for j in active:
            last[j]=i
            y[j,i]=1
    assert fresh==target
    bits=np.zeros((m,n+k-1),dtype=np.int8)
    for t in range(n):bits[:,t:t+k]|=y[:,t,None]
    # Reconstruct independently from the generated bits.
    observed=(np.lib.stride_tricks.sliding_window_view(bits,k,axis=1).sum(axis=-1)==k)
    assert np.array_equal(observed,y)
    assert observed.any(axis=1).sum()==target
    assert np.array_equal(observed.sum(axis=0),w)
    assert np.array_equal((observed[:,1:]&observed[:,:-1]).sum(axis=0),v)
    for actual,lower,upper in [(w,w0,w1),(v,v0,v1)]:
        assert all(lo<=z<=hi for z,lo,hi in zip(actual,lower,upper,strict=True))
    return bits


def validate(q,k,radius,m,all_points):
    n=(len(q)+1)//2
    low=q-radius
    high=q+radius
    args=(low[:n],high[:n],low[n:],high[n:],k,m)
    a,b=sharp(*args)
    assert 0<=a<=b<=m
    tests=list(range(a,b+1)) if all_points else sorted(set([a,b]))
    possible=0
    for target in tests:
        assert realize(*args,int(target)) is not None
        possible+=1
    impossible=0
    for target in [a-1,b+1]:
        if target<0 or target>m:continue
        assert realize(*args,int(target)) is None
        impossible+=1
    return np.array([possible,impossible])


def main():
    from reader import series
    from robust import query
    start=time.process_time()
    rng=np.random.default_rng(57629)
    small=np.zeros(2,dtype=int)
    nsmall=0
    for h in range(1,11):
        for k in range(1,h+1):
            m=13
            data=rng.integers(2,size=(12,m,h))
            for q in query(data,k):
                d=rng.integers(0,5,size=q.shape)
                small+=validate(q,k,d,m,True)
                nsmall+=1
    print("synthetic boxes",nsmall,"witnesses and exclusions",small.tolist())
    weather=np.zeros(2,dtype=int)
    table=np.vstack([query(item["forecast"],4) for item in series()])
    sample=table[rng.choice(len(table),256,replace=False)]
    for q in sample:
        for radius in (0,1,2):weather+=validate(q,4,radius,51,False)
    result=dict(small_boxes=nsmall,small_witnesses=int(small[0]),small_infeasible=int(small[1]),
                weather_boxes=len(sample)*3,weather_witnesses=int(weather[0]),weather_infeasible=int(weather[1]),
                cpu_s=time.process_time()-start)
    print(json.dumps(result))
    Path("witness.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
