"""Sharp bounds for runs from rectangular interval answers.

Scalar inputs are Python numbers (integers, floats or Fractions). The public
function returns None when no law can meet the query intervals. Complexity is
linear in the number of window starts and uses a sliding max-plus product.
"""
from __future__ import annotations

import numpy as np


def compose(left,right):
    a,b,c,d=left
    e,f,g,h=right
    return (max(a+e,b+g),max(a+f,b+h),max(c+e,d+g),max(c+f,d+h))


def windows(ops,width):
    # FIFO aggregate queue. Cumulative products in the output stack are
    # composed in reverse push order. The input stack retains forward order.
    front=[]
    back=[]
    for op in ops:
        if len(front)+len(back)==width:
            if not front:
                while back:
                    previous=back.pop()[0]
                    front.append(compose(previous,front[-1]) if front else previous)
            front.pop()
        back.append((op,compose(back[-1][1],op) if back else op))
        if len(front)+len(back)==width:
            yield compose(front[-1],back[-1][1]) if front else back[-1][1]


def sharp(w_min,w_max,v_min,v_max,k,total=1):
    """Return sharp lower/upper run mass or None if the input box is infeasible.

    w and v concern all-one windows of lengths k and k+1, in ascending
    starting-position order. All values use the same units as total.
    """
    n=len(w_min)
    if n<1 or k<1 or total<=0 or len(w_max)!=n or len(v_min)!=n-1 or len(v_max)!=n-1:
        raise ValueError("Invalid shape or scale")
    u=[min(total,x) for x in w_max]
    g=[max(0,x) for x in v_min]
    ell=[max(0,x,g[i-1] if i>0 else 0,g[i] if i+1<n else 0) for i,x in enumerate(w_min)]
    cap=[min(x,u[i],u[i+1]) for i,x in enumerate(v_max)]
    if any(x>y for x,y in zip(ell,u)) or any(x>y for x,y in zip(g,cap)):return None
    def ops():
        for i,x in enumerate(ell):
            h=cap[i] if i+1<n else 0
            yield (0,-h,x,max(0,x-h))
    lower=max(op[2] for op in windows(ops(),min(n,k+1)))
    if lower>total:return None
    return lower,min(total,sum(u)-sum(g))


def reference(w_min,w_max,v_min,v_max,k,total=1):
    """Batched O(kN) arithmetic check by a backward recurrence on each block."""
    w_min,w_max,v_min,v_max=[np.asarray(z) for z in (w_min,w_max,v_min,v_max)]
    n=w_min.shape[-1]
    width=min(n,k+1)
    u=np.minimum(total,w_max)
    g=np.maximum(0,v_min)
    ell=np.maximum(0,w_min)
    ell[...,:-1]=np.maximum(ell[...,:-1],g)
    ell[...,1:]=np.maximum(ell[...,1:],g)
    cap=np.minimum(v_max,np.minimum(u[...,1:],u[...,:-1]))
    ok=(ell<=u).all(axis=-1)&(g<=cap).all(axis=-1)
    q=ell[...,width-1:]
    p=np.zeros_like(q)
    for lag in range(width-2,-1,-1):
        col=slice(lag,lag+n-width+1)
        p=np.maximum(p,q-cap[...,col])
        q=np.maximum(q,p+ell[...,col])
    lower=q.max(axis=-1)
    upper=np.minimum(total,u.sum(axis=-1)-g.sum(axis=-1))
    return np.stack([lower,upper],axis=-1),ok&(lower<=total)
