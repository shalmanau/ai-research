"""Compact spatial-layout adapter for our own CNN activation tensors.

Inputs are channels-last [examples, height, width, channels]. Each spatial side is a power
of two. The label-free calibration set and future examples must share a tensor convention.
Only the order and direction of the binary spatial axes may change. Channels must match.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

def pair_moments(activations):
    x=np.asarray(activations,dtype=np.float32)
    if x.ndim!=4 or min(x.shape)<1 or not np.isfinite(x).all():
        raise ValueError('Provide finite maps [batch,height,width,channels]')
    b,h,w,c=x.shape
    if h&(h-1) or w&(w-1) or h*w<2:raise ValueError('Both spatial sizes must be powers of two')
    n=h*w;x=x.reshape(b,n,c)
    x=(x-x.mean((0,1),keepdims=True))/np.sqrt(x.var((0,1),keepdims=True)+1.e-6)
    parts=[]
    for j in range(n.bit_length()-1):
        p=x.reshape(b,-1,2,1<<j,c)
        z=np.concatenate((p[:,:,0],p[:,:,1]),-1).reshape(-1,2*c).astype(float)
        z=np.column_stack([z,np.ones(len(z))])
        parts.append(z.T@z/len(z))
    return np.stack(parts)

def template(reference):
    M=pair_moments(reference)
    mu=M[:,:-1,-1]
    sigma=M[:,:-1,:-1]-mu[:,:,None]*mu[:,None,:]
    q=len(mu[0])
    ridge=.001*max(np.trace(sigma,axis1=-2,axis2=-1).mean()/q,1.e-12)
    bases=[]
    for mean,cov in zip(mu,sigma):
        v=np.column_stack([np.eye(q),-mean])
        bases.append(v.T@np.linalg.solve(cov+ridge*np.eye(q),v))
    return np.stack(bases)

def orientation_costs(reference_kernel,calibration):
    y=pair_moments(calibration)
    w=np.asarray(reference_kernel,dtype=float)
    if y.shape!=w.shape or not np.isfinite(w).all():raise ValueError('Incompatible template')
    c=(w.shape[-1]-1)//2
    idx=np.r_[np.arange(c,2*c),np.arange(c),2*c]
    p=w.reshape(len(w),-1)
    return tuple(p@v.reshape(len(y),-1).T for v in (y,y[:,idx][:,:,idx]))

@dataclass(frozen=True)
class Layout:
    order:tuple
    directions:tuple
    gap:float

    @property
    def spatial_index(self):
        target=np.arange(1<<len(self.order));source=np.zeros_like(target)
        for k,(bit,change) in enumerate(zip(self.order,self.directions)):
            source|=(((target>>k)&1)^change)<<bit
        return source

    def apply(self,batch):
        x=np.asarray(batch)
        if x.ndim!=4 or x.shape[1]*x.shape[2]!=(1<<len(self.order)):
            raise ValueError('Incompatible spatial size')
        b,h,w,c=x.shape
        return np.ascontiguousarray(x.reshape(b,h*w,c)[:,self.spatial_index].reshape(b,h,w,c))

def choose(forward,backward):
    z=np.minimum(forward,backward)
    r,o=linear_sum_assignment(z)
    signs=(forward[r,o]>backward[r,o]).astype(int)
    # Any competitor of the same order flips at least one sign. An order competitor
    # excludes at least one selected edge, so L constrained assignments suffice.
    best=z[r,o].sum()
    delta=np.abs(forward[r,o]-backward[r,o]).min()
    if len(r)>1:
        for i,j in zip(r,o):
            costs=z.copy();costs[i,j]=np.inf
            q,p=linear_sum_assignment(costs)
            delta=min(delta,costs[q,p].sum()-best)
    return Layout(tuple(map(int,o)),tuple(map(int,signs)),float(max(0.,delta)))

def calibrate(reference_kernel,calibration):
    return choose(*orientation_costs(reference_kernel,calibration))
