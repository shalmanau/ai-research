"""Sharp bounds for a truncated family of interval forecasts via a capped-age DAG."""
import numpy as np
from .bounds import Network
from .runs import flows

def age_graph(q,K,k,zero_memory=None):
    """One case. Resolved ages are 1,...,K-2 and top age represents >= K-1.
    zero_memory optionally limits all-zero interval information.
    """
    h=q.shape[-1]
    assert 2<=K<=h and 1<=k<=K
    caps=((K if zero_memory is None else zero_memory)-1,K-1)
    assert 1<=caps[0]<=caps[1]
    nodes={}
    for t in range(h):
        for b in (0,1):
            for r in range(1,min(t+1,caps[b])+1):
                nodes[t,b,r]=2+len(nodes)
    edges=[]
    for b in [0,1]:
        edges.append((0,nodes[0,b,1],q[b,0,0],bool(k==1 and b)))
    for (t,b,r),v in nodes.items():
        i=t-r+1
        exact=(i>0 and r<caps[b])
        weight=q[b,i,t]-(q[b,i-1,t] if exact else 0.)
        if t==h-1:
            edges.append((v,1,weight,False))
            continue
        stay=q[b,i,t+1]-(q[b,i-1,t+1] if exact else 0.)
        change=weight-stay
        assert min(stay,change)>=-1.e-9
        edges.append((v,nodes[t+1,b,min(r+1,caps[b])],stay,bool(b and r>=k-1)))
        edges.append((v,nodes[t+1,1-b,1],change,bool(k==1 and not b)))
    return len(nodes)+2,edges

def sharp_capped(q,K,k,zero_memory=None):
    bounds=[]
    for row in q:
        n,edges=age_graph(row,K,k,zero_memory)
        safe,hit=Network(n),Network(n)
        for u,v,w,marked in edges:
            if marked:hit.add(u,1,w)
            else:
                safe.add(u,v,w)
                if v!=1:hit.add(u,v,w)
        lo=1-safe.value();hi=hit.value()
        assert -1e-8<=lo<=hi+1e-8 and hi<=1+1e-8
        bounds.append([max(lo,0.),min(hi,1.)])
    return np.array(bounds)

def elementary(q,k):
    """Use marginal, union, counting and complements. No optimization."""
    h=q.shape[-1]
    f=flows(q)[:,1]
    expected=np.triu(f,k=k-1).sum(axis=(1,2))
    any_one=1-q[:,0,0,-1]
    short=f.sum(axis=(1,2))-expected
    lo=np.maximum.reduce([np.diagonal(q[:,1],offset=k-1,axis1=-2,axis2=-1).max(1),
                          expected/((h+1)//(k+1)),any_one-short])
    hi=np.minimum(expected,any_one)
    return np.stack([lo,hi],axis=1)
