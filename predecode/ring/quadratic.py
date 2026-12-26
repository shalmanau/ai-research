"""Simultaneous quadratic tests in every leave-one-out window.

Structural costs use exact rational ranks for integer Toeplitz coefficients.
The executable compiler uses orthonormal bases in float64.
"""
from functools import lru_cache,reduce
import math
import numpy as np

def steps(n):
    assert isinstance(n,int) and n>=2 and n&(n-1)==0
    return tuple(1<<j for j in range(n.bit_length()-1))
@lru_cache(maxsize=16384)
def leaves(p):
    # p is the bit mask of offsets already used.
    a=[0]
    for j in range(p.bit_length()):
        if (p>>j)&1:a+=[s+(1<<j) for s in a]
    return tuple(a)
def extents(M,p,a,b):
    assert 0<=p<M and a in steps(M) and not p&a and b in (0,1)
    t=M-1-p-a
    return -b*a-t,M-1-b*a
def structure(w,p,a,b):
    M=len(w);l,r=extents(M,p,a,b)
    S=np.asarray(leaves(p));J=np.setdiff1d(np.arange(l,r+1),S)
    A=np.asarray(w)[abs(S[:,None]-S)]
    B=np.asarray(w)[abs(J[:,None]-S)]
    return S,J,A,B
def rank_add(base,row):
    """Integer row echelon. Fraction-free elimination including the pivot step."""
    row=dict(row)
    while row:
        pivot=min(row)
        if pivot not in base:
            base[pivot]=row
            return True
        v=base[pivot]
        a=row[pivot];b=v[pivot]
        common=math.gcd(a,b)
        b//=common;a//=common
        if b!=1:row={k:c*b for k,c in row.items()}
        for k,c in v.items():
            val=row.get(k,0)-a*c
            if val:row[k]=val
            elif k in row:del row[k]
        if len(row)>1:
            d=reduce(math.gcd,row.values())
            if d>1:row={k:c//d for k,c in row.items()}
    return False
def sparse_rows(w,p,a,b):
    l,r=extents(len(w),p,a,b)
    S=leaves(p)
    inside=set(S)
    B,A={},{}
    nnz=[(j,int(c)) for j,c in enumerate(w) if c]
    for col,s in enumerate(S):
        for d,c in nnz:
            for j in ((s+d,s-d) if d else (s,)):
                if l<=j<=r:
                    (A if j in inside else B).setdefault(j,{})[col]=c
    return list(B.values()),list(A.values())
def check(w):
    steps(len(w))
    if not all(isinstance(z,(int,np.integer)) for z in w):raise TypeError('exact cost expects integer coefficients')
    return tuple(int(k) for k in w)
def cost_parts(w,p,a,b=0):
    base={}
    B,A=sparse_rows(w,p,a,b)
    for v in B:rank_add(base,v)
    r=len(base)
    add=0 if r==len(leaves(p)) else int(any(rank_add(base,v) for v in A))
    return r,add
def profile(w,plan):
    w=check(w)
    assert tuple(sorted(plan))==steps(len(w))
    p=0;z=[]
    for a in plan:
        r,q=cost_parts(w,p,a)
        z.append(r+q)
        p|=a
    return tuple(z)
def optimum(w):
    w=check(w);M=len(w);S=steps(M)
    @lru_cache(None)
    def cost(p,a):
        return sum(cost_parts(w,p,a))
    D={0:(0,())}
    for p in range(M-1):
        m,order=D[p]
        for a in S:
            if p&a:continue
            u=p|a
            proposal=max(m,cost(p,a)),order+(a,)
            if u not in D or proposal<D[u]:D[u]=proposal
    best,plan=D[M-1]
    count=[0]*M;count[0]=1
    for p in range(M-1):
        for a in S:
            if not p&a and cost(p,a)<=best:count[p|a]+=count[p]
    return dict(width=best,plan=plan,profile=profile(w,plan),ties=count[-1],transitions=cost.cache_info().currsize)
def lag(M,d):
    assert 0<=d<M
    return tuple(int(k==d) for k in range(M))
def direct(x,w):
    """Reference, for all outputs on the last axis."""
    n=len(w)+1
    assert x.shape[-1]==n
    y=x[...,(np.arange(n)[:,None]-np.arange(n-1))%n]
    W=np.asarray(w)[abs(np.arange(n-1)[:,None]-np.arange(n-1))]
    return np.sum((y@W)*y,-1)
def energy(x,A):
    return ((x@A)*x).sum(-1)
class Edge:
    def __init__(self,w,p,a,b):
        self.S,_,self.A,B=structure(w,p,a,b)
        self.r,self.extra=cost_parts(w,p,a,b)
        self.width=self.r+self.extra
        self.T=np.linalg.svd(B.astype(float),full_matrices=False)[-1][:self.r]
        if self.r and np.linalg.norm(B-B@self.T.T@self.T)>1.e-7*(1+np.linalg.norm(B)):
            raise ValueError('Ill-conditioned numeric basis')
    def send(self,x,q):
        z=x@self.T.T
        if self.extra:z=np.concatenate([z,q[...,None]],axis=-1)
        assert z.shape[-1]==self.width
        return z
    def receive(self,z):
        x=z[...,:self.r]@self.T
        q=z[...,self.r] if self.extra else energy(x,self.A)
        return x,q
class Compile:
    """Only incoming messages survive each layer. No skip connections or recomputed windows."""
    def __init__(self,w,plan):
        self.w=check(w)
        self.profile=profile(w,plan);self.edges=[]
        p=0
        for a in plan:
            left,right=Edge(w,p,a,0),Edge(w,p,a,1)
            assert left.width==right.width
            u=left.S
            cross=np.asarray(w)[abs(u[:,None]-(u+a))]
            merge=np.argsort(np.r_[u,u+a])
            self.edges.append((a,left,right,cross,merge))
            p|=a
    def __call__(self,x):
        assert x.shape[-1]==len(self.w)+1
        z=x.astype('float64')[...,None];q=self.w[0]*z[...,0]**2
        for a,l,r,cross,merge in self.edges:
            m0=l.send(z,q)
            m1=np.roll(r.send(z,q),a,axis=-2)
            del z,q
            u,f=l.receive(m0);v,g=r.receive(m1)
            q=f+g+2*((u@cross)*v).sum(-1)
            z=np.concatenate((u,v),axis=-1)[...,merge]
        return q
if __name__=='__main__':
    for d in (1,2,4,8,16,32):
        w=lag(64,d);plan=steps(64)
        print(d,profile(w,plan),profile(w,plan[::-1]),optimum(w))
