"""Sharp probability range from two families of possibly rounded extremum queries.

No singleton or additional moment constraints are imposed. See bands.md.
"""
import math
import numpy as np


def exact(w,v):
    """Vectorized feasible point tables, final axis lists starting positions."""
    w=np.asarray(w,dtype=float);v=np.asarray(v,dtype=float)
    if w.shape[:-1]!=v.shape[:-1] or w.shape[-1]!=v.shape[-1]+1:
        raise ValueError('incompatible lengths')
    zero=np.zeros_like(w[...,:1])
    starts=w-np.concatenate([zero,v],axis=-1)
    ends=w-np.concatenate([v,zero],axis=-1)
    return starts,ends


def point(k,w,v,m=1,tol=1.e-10):
    """Work in probabilities or in counts with total mass m."""
    if k<1 or m<=0:raise ValueError('expected positive k and m')
    a,b=exact(w,v)
    if np.any(a< -tol) or np.any(b< -tol) or np.any(np.asarray(v)< -tol):
        raise ValueError('negative starts, ends or overlaps')
    A=np.cumsum(a,axis=-1)
    B=np.cumsum(b,axis=-1)
    loads=A.copy()
    loads[...,k+1:]-=B[...,:-k-1]
    d=loads.max(axis=-1)
    if np.any(d>m+tol):raise ValueError('overloaded time point')
    return np.stack([d,np.minimum(m,A[...,-1])],axis=-1)


class Bands:
    """Difference constraints. Node zero is the common origin.
    A_i and B_i have IDs 2i+1, 2i+2. The terminal equality is implicit in v.
    """
    def __init__(self,k,wl,wu,vl,vu,m=1,integer=False):
        if k<1 or m<=0 or (integer and int(m)!=m):
            raise ValueError('invalid length or total mass')
        self.scale=int(m) if integer else float(m)
        self.integer=integer
        n=len(wl)
        if n<1 or len(wu)!=n or len(vl)!=n-1 or len(vu)!=n-1:
            raise ValueError('incompatible band shapes')
        self.size=2*n+1
        self.edges=[]
        self.loads=[]
        def bounds(x,y,lo,hi):
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise ValueError('nonfinite endpoint')
            lo=max(0.,lo);hi=min(m,hi)
            if integer:lo,hi=math.ceil(lo),math.floor(hi)
            if lo>hi:raise ValueError('empty interval')
            self.edges.extend([(y,x,hi),(x,y,-lo)])
        for i in range(n):
            A=2*i+1;B=A+1
            prevA=max(0,A-2);prevB=B-2
            # A and B do not decrease, v=A-B>=0.
            self.edges.extend([(A,prevA,0),(B,prevB,0)])
            bounds(A,prevB,wl[i],wu[i])
            if i==n-1:bounds(A,B,0,0)
            else:bounds(A,B,vl[i],vu[i])
            self.loads.append((max(0,B-2*(k+1)),A))

    def solve(self,d):
        """Largest potentials if feasible at maximum load d, otherwise None."""
        edges=self.edges+[(u,v,d) for u,v in self.loads]
        z=[0]+[math.inf]*(self.size-1)
        tol=0 if self.integer else self.scale*1.e-12
        for _ in range(self.size):
            stable=True
            for u,v,c in edges:
                candidate=z[u]+c
                if candidate+tol<z[v]:
                    stable=False
                    z[v]=candidate
            if stable:
                assert all(math.isfinite(x) for x in z)
                return z
        return None

    def range(self,tol=1.e-9):
        """Exact integer range or an upper bracket on the lower endpoint within tol."""
        mass=self.scale
        z=self.solve(mass)
        if z is None:raise ValueError('no probability law is compatible with the bands')
        upper=min(mass,z[-1])
        low,high=0,mass
        if self.integer:
            while low<high:
                mid=(low+high)//2
                if self.solve(mid) is None:low=mid+1
                else:high=mid
        else:
            if tol<=1.e-11*mass:raise ValueError('tolerance below numerical precision')
            while high-low>tol:
                mid=(low+high)/2
                if self.solve(mid) is None:low=mid
                else:high=mid
        return min(high,upper),upper


def display_bands(k,w,v,m,bins=100):
    """Counts compatible with display round(x*bins/m), half upward.
    The inputs are displayed integers in 0..bins, not original frequencies.
    """
    if not isinstance(m,int) or m<=0 or not isinstance(bins,int) or bins<=0:
        raise ValueError('invalid count or display resolution')
    def limit(a):
        a=np.asarray(a)
        if not (np.issubdtype(a.dtype,np.integer) and np.all((0<=a)&(a<=bins))):
            raise ValueError('invalid displayed integers')
        a=a.astype(np.int64)
        lower=((2*a-1)*m+2*bins-1)//(2*bins)
        upper=((2*a+1)*m-1)//(2*bins)
        return np.maximum(0,lower),np.minimum(m,upper)
    return Bands(k,*limit(w),*limit(v),m=m,integer=True)

