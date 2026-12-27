"""Exact integer grids preserving a fixed alert threshold on every period."""
import ctypes
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiments.episodes import quant as q


def prefixes(c):
    """Number of distinct delayed frontier values through each index, prepended zero."""
    c = np.asarray(c)
    if c.ndim!=2 or c.shape[1]<1 or not np.issubdtype(c.dtype,np.integer):
        raise ValueError('expected a batch of nonempty integer frontiers')
    idx=np.arange(c.shape[1])
    if (c < -1).any() or (c>idx).any() or (np.diff(c,axis=1)<0).any():
        raise ValueError('invalid frontier')
    p=np.zeros((len(c),len(idx)+1),dtype=np.int32)
    rows,cols=np.nonzero((c>=0)&(c<idx))
    p[rows,c[rows,cols]+1]=1
    return np.cumsum(p,axis=1)


def requirements(c,k):
    """Three columns constrain T, R-T and R respectively, each from below."""
    if k<1:raise ValueError('k must be positive')
    pref=prefixes(c)
    i=np.arange(c.shape[1])
    earlier=pref[:,np.maximum(0,i-k)]
    after=np.take_along_axis(pref,c+1,axis=-1)
    before=np.take_along_axis(pref,np.maximum(0,c),axis=-1)
    t=1+(pref[:,1:]-after).max(-1)
    gap=np.maximum(0,(before-earlier).max(-1))
    load=(pref[:,1:]-earlier).max(-1)
    return np.stack([t,gap,load],axis=1)


def capacity(req,r,t):
    if not (1<=t<=r):raise ValueError('invalid count level')
    return (np.asarray(req)<=[t,r-t,r]).all(-1)


def minimal(req,a=1,b=5):
    """Minimum counts for threshold a/b and for an unconstrained count cutoff."""
    if not 0<a<b:raise ValueError('invalid threshold')
    t,gap,load=req.T
    fixed=np.maximum.reduce([b*(t-1)//a+1,(b*gap+(b-a)-1)//(b-a),load])
    free=np.maximum(t+gap,load)
    return fixed,free


def construct(c,k,r,t):
    """A feasible witness on admissible rows. Infeasible rows are all -1."""
    ok=capacity(requirements(c,k),r,t)
    p=prefixes(c)
    raised=t+np.take_along_axis(p,np.maximum(c,0),axis=-1)
    a=np.maximum(p[:,1:],np.where(c>=0,raised,0))
    x=np.concatenate([a-p[:,:-1],a[:,:-1]-p[:,1:-1]],axis=1)
    x[~ok]=-1
    return x.astype(np.int32)


@lru_cache(maxsize=1)
def _load():
    lib=ctypes.CDLL(str(Path('local/quant.so').resolve()))
    fn=lib.threshold_panel
    matrix=np.ctypeslib.ndpointer(np.int32,ndim=2,flags='C_CONTIGUOUS')
    fn.argtypes=[matrix,*([ctypes.c_int]*8),matrix]
    fn.restype=ctypes.c_int
    return fn


def encode(counts,k,m,r,source_T,target_T,shared=False):
    """Optimal all-entry/all-period fidelity under threshold equality.

    If shared=True, optimize only among the shared-shift releases. Infeasible
    rows are returned as all -1. Never interpret them as probability counts.
    """
    x=q._narrow(counts)
    result=np.empty_like(x)
    code=_load()(x,len(x),(x.shape[1]+1)//2,k,m,r,source_T,target_T,
                 int(shared),result)
    if code==-2:raise ValueError('infeasible source counts')
    if code!=0:raise ValueError('invalid encoder options or implementation error')
    return result
