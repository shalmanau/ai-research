"""Illustrative long-window scaling. Compare all endpoints with one graph threshold."""
from __future__ import annotations

import time
from statistics import median

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import bellman_ford,NegativeCycleError

from box import sharp
from report import write_csv


def risk_test(w0,w1,v0,v1,k,m):
    # The upper endpoint can be obtained immediately, then an uncapped
    # Bellman-Ford feasibility check suffices for the robust lower threshold.
    n=len(w0)
    upper=min(m,sum(w1)-sum(v0))
    scale=5*(n+1)
    edges={}
    def add(a,b,z):
        edges[a,b]=min(edges.get((a,b),z),z)
    for i in range(n):
        add(n+i,i,w1[i]*scale)
        add(i,n+i,-w0[i]*scale)
        if i:
            add(n+i,i-1,v1[i-1]*scale)
            add(i-1,n+i,-v0[i-1]*scale)
            add(i,i-1,0)
            add(n+i,n+i-1,0)
        add(n+max(0,i-k),i,(n+1)*m-1)
        add(2*n,i,0)
        add(2*n,n+i,0)
    ij=np.asarray(list(edges))
    matrix=csr_matrix((np.asarray(list(edges.values()),dtype=np.float64),(ij[:,0],ij[:,1])),shape=(2*n+1,2*n+1))
    try:
        bellman_ford(matrix,indices=2*n,directed=True)
        return -1 if upper<m/5 else 0
    except NegativeCycleError:
        return 1


def sample(n,seed):
    rng=np.random.default_rng(seed)
    # Single active interval per path for deterministic, compatible long-box tests.
    m=51
    k=max(2,n//4)
    start=rng.integers(0,n,size=(m,1))
    end=np.minimum(n,start+rng.integers(1,n//2+1,size=(m,1)))
    y=(start<=np.arange(n))&(np.arange(n)<end)
    w=y.sum(axis=0)
    v=(y[:,:-1]&y[:,1:]).sum(axis=0)
    return (np.maximum(0,w-1).tolist(),np.minimum(m,w+1).tolist(),
            np.maximum(0,v-1).tolist(),np.minimum(m,v+1).tolist(),k,m)


def main():
    rows=[]
    for n in (16,64,256,1024,4096):
        queue=[]
        graph=[]
        for seed in range(57625,57632):
            args=sample(n,seed)
            now=time.process_time()
            a,b=sharp(*args)
            queue.append(time.process_time()-now)
            now=time.process_time()
            value=risk_test(*args)
            graph.append(time.process_time()-now)
            assert value==(1 if a>=10.2 else -1 if b<10.2 else 0)
        row=dict(n=n,k=args[-2],cases=len(queue),queue_pair_us=median(queue)*1.e6,
                 scipy_decision_us=median(graph)*1.e6,ratio=median(graph)/median(queue))
        print(row)
        rows.append(row)
    write_csv("box_bench.csv",rows)
if __name__=="__main__":main()
