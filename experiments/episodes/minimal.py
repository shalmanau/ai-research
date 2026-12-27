"""Which contiguous extremum queries can change sharp duration-risk bounds?

Assume that singleton marginals are free. The adjacent 00 and 11 moments are
affinely equivalent given the singletons. Use 11 as the representative.
The input to 'minimal_bounds' must admit some feasible completion.
"""
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

from .bounds import Network


def required(h,k):
    """Boolean selection q[b,i,j]. Zero-based positions, inclusive intervals."""
    if not 2 <= k <= h:
        raise ValueError('require H >= k >= 2')
    keep = np.zeros((2,h,h),dtype=bool)
    t = np.arange(h)
    keep[1,t,t] = True
    for i in range(h):
        for j in range(i+1,h):
            length=j+1-i
            if length in (k,k+1):
                keep[1,i,j]=True
            if h<=2*k:
                continue
            if i>=k-1 and j<=h-k:
                keep[int(length==2),i,j]=True
            if length < k and i>=k and j<=h-k-1:
                keep[1,i,j]=True
    return keep


@lru_cache(None)
def _linear(h,k):
    """Symbolically collect all contracted capacities in the independent coordinates
    1, p_i, q^1_{i,i+1}, q^b_{i,j} for j>=i+2. Verify cancellation of omitted
    coordinates, returning a sparse operator that needs only the requested inputs.
    """
    assert h>2*k>=4
    indices=tuple(zip(*np.nonzero(required(h,k))))
    keys={v:d+1 for d,v in enumerate(indices)}
    # Labels 0 and 1 designate the two contracted regions.
    def node(i,b):
        if i<k+b:return 0
        if i>h-k-1+b:return 1
        return 2+2*(i-k-b)+b
    n=2+2*(h-2*k)
    coefficients={}
    def add(edge,b,i,j,sign):
        if i<0 or j>=h:return
        def put(key,z):
            c=coefficients.setdefault(edge,{})
            c[key]=c.get(key,0)+z
        if b or j>=i+2:
            put((b,i,j),sign)
        else:
            put(None,sign)
            put((1,i,i),-sign)
            if j>i:
                put((1,j,j),-sign)
                put((1,i,j),sign)
    for b in (0,1):
        for i in range(h):
            u=node(i,b)
            if u==1:continue
            for j in range(i,h):
                v=node(j+1,1-b)
                if v==0:continue
                marked=b==1 and j-i+1>=k
                edge=(u,1 if marked else v,marked)
                add(edge,b,i,j,1)
                add(edge,b,i-1,j,-1)
                add(edge,b,i,j+1,-1)
                add(edge,b,i-1,j+1,1)
    edges=list(coefficients)
    rows=[];cols=[];vals=[]
    for row,e in enumerate(edges):
        for key,z in coefficients[e].items():
            if z==0:continue
            assert key is None or key in keys,(h,k,e,key,z)
            rows.append(row);cols.append(0 if key is None else keys[key]);vals.append(z)
    mat=csr_matrix((vals,(rows,cols)),shape=(len(edges),len(keys)+1),dtype=float)
    return n,edges,mat,tuple(np.array(v) for v in zip(*indices))


def minimal_bounds(q,k):
    """Evaluate sharp bounds with the minimum universal nonadaptive mask set.
    Values outside 'required' may be NaN. For exact feasible inputs only.
    """
    h=q.shape[-1]
    if h<=2*k:
        assert 2<=k<=h
        def total(r):
            return np.diagonal(q[:,1],offset=r-1,axis1=-2,axis2=-1).sum(axis=1)
        prob=total(k)-total(k+1)
        return np.stack([prob,prob],axis=1)
    n,edges,mat,indices=_linear(h,k)
    values=q[(slice(None),)+indices]
    cap=(mat@np.c_[np.ones(len(values)),values].T).T
    if not np.all(np.isfinite(cap)) or cap.min() < -1e-8:
        raise ValueError('incompatible or missing required inputs')
    bounds=[]
    for capacities in cap:
        safe,hit=Network(n),Network(n)
        for (u,v,marked),weight in zip(edges,capacities):
            if not marked:safe.add(u,v,weight)
            if marked or v!=1:hit.add(u,v,weight)
        lo=1.-safe.value()
        hi=hit.value()
        assert -1e-8<=lo<=hi+1e-8 and hi<=1+1e-8
        bounds.append([max(0.,lo),min(1.,hi)])
    return np.array(bounds)


def distinguishing_laws(h,k,b,i,j):
    """Two uniform laws coinciding off a required nonsingleton query.
    For adjacent intervals the 00 query changes together with 11.
    """
    if j<=i or not required(h,k)[b,i,j]:
        raise ValueError('expected a required nonsingleton query')
    length=j-i+1
    # For an adjacent pair at the left boundary a third path creates a
    # potential earlier breach that can be coupled only in the second law.
    if length==2 and k>2 and (i==k-1 or j==h-k):
        if j==h-k:
            a,c=distinguishing_laws(h,k,b,h-1-j,h-1-i)
            return a[:,::-1],c[:,::-1]
        assert h>=2*k+1 and i==k-1
        laws=np.zeros((2,3,h),dtype=int)
        for d in (0,1):
            for x in (0,1):
                y=x^d
                z=laws[d,x]
                z[:i]=1-x
                z[i]=x;z[j]=y
                z[j+1:j+1+k]=1-y
            laws[d,2,:k]=1
        return tuple(laws)
    laws=np.zeros((2,2,h),dtype=int)
    for d in (0,1):
        for x in (0,1):
            y=x^d
            z=laws[d,x]
            z[i]=x;z[j]=y
            z[i+1:j]=b
            if b==0:
                z[i-k+1:i]=1
                z[j+1:j+k]=1
            elif length<k:
                z[i-k:i]=1-x
                z[j+1:j+1+k]=1-y
            elif k==2 and length==2:
                if i:z[i-1]=1-x
                if j+1<h:z[j+1]=1-y
    return tuple(laws)
