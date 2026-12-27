"""Sharp identification intervals for the event that at least one one-run lasts k steps.
All bounds are conditional on *feasible estimated* moments, never calibration guarantees.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from .runs import flows

class Network:
    """Small floating-capacity Dinic implementation. Source=0, sink=1."""
    def __init__(self,n):
        self.adj=[[] for _ in range(n)]
        self.cap=[]
        self.to=[]
    def add(self,i,j,c):
        if c<=1.e-14:return
        self.adj[i].append(len(self.cap))
        self.adj[j].append(len(self.cap)+1)
        self.to.extend([j,i]); self.cap.extend([float(c),0.])
    def value(self):
        eps=1.e-14
        value=0.
        while True:
            level=[-1]*len(self.adj);level[0]=0
            queue=[0]
            for i in queue:
                for e in self.adj[i]:
                    j=self.to[e]
                    if self.cap[e]>eps and level[j]<0:
                        level[j]=level[i]+1;queue.append(j)
            if level[1]<0:
                return value
            ptr=[0]*len(self.adj)
            def dfs(i,flow):
                if i==1:return flow
                while ptr[i]<len(self.adj[i]):
                    e=self.adj[i][ptr[i]]
                    j=self.to[e]
                    if self.cap[e]>eps and level[j]==level[i]+1:
                        sent=dfs(j,min(flow,self.cap[e]))
                        if sent>eps:
                            self.cap[e]-=sent; self.cap[e^1]+=sent
                            return sent
                    ptr[i]+=1
                return 0.
            while True:
                add=dfs(0,1.)
                if add<=eps:break
                value+=add

def sharp_from_flow(f,k):
    """f[b,i,j] is the marginal mass of a maximal b-run from i through j."""
    h=f.shape[1]
    if k>h:return 0.,0.
    if k<=0:return 1.,1.
    safe=Network(2*h+2)
    hit=Network(2*h+2)
    for b in (0,1):
        for g in (safe,hit):g.add(0,2+b,f[b,0].sum())
        for i,j in zip(*np.where(f[b]>1.e-14)):
            u=2+2*int(i)+b
            v=2+2*(int(j)+1)+(1-b) if j+1<h else 1
            if b==1 and j-i+1>=k:
                hit.add(u,1,f[b,i,j])
            else:
                safe.add(u,v,f[b,i,j])
                if v!=1:hit.add(u,v,f[b,i,j])
    lo,hi=1.-safe.value(),hit.value()
    assert -1e-9<=lo<=hi+1e-9 and hi<=1+1e-9,(lo,hi)
    return max(0.,lo),min(1.,hi)

def sharp_full(q,k):
    return np.array([sharp_from_flow(f,k) for f in flows(q)])

@lru_cache(None)
def _lp_design(h,k):
    """Edge-occupation LP given only singleton and adjacent probabilities.
    States 0..k-1 encode current age (0 is a zero). States k,k+1 encode
    having hit already, with last symbol 0 or 1 respectively.
    """
    assert h>=2 and 2<=k<=h
    s=k+2
    ii=[];jj=[];vv=[]
    def col(t,r,b):return (t*s+r)*2+b
    def transition(r,b):
        if r>=k:return k+b
        if not b:return 0
        return r+1 if r+1<k else k+1
    def add(terms):
        nonlocal count
        for c,v in terms:ii.append(count);jj.append(c);vv.append(v)
        count+=1
    count=0
    dest=[[] for _ in range(s)]
    for r in range(s):
        for b in [0,1]:dest[transition(r,b)].append((r,b))
    # state recursion
    for t in range(h-1):
        for r in range(s):
            terms=[(col(t,r,b),1.) for b in [0,1]]
            if t:terms+=[(col(t-1,u,b),-1.) for u,b in dest[r]]
            add(terms)
    # P(X_{t+1}=1), P(X_t=1, X_{t+1}=1) fix each remaining pair table.
    for t in range(h-1):
        add([(col(t,r,1),1.) for r in range(s)])
        add([(col(t,r,1),1.) for r in range(s) if r not in (0,k)])
    c=np.zeros((h-1)*s*2)
    for r in [k,k+1]:
        for u,b in dest[r]:c[col(h-2,u,b)]=1.
    return csr_matrix((vv,(ii,jj)),shape=(count,len(c))),c

def sharp_adjacent(q,k):
    h=q.shape[-1]
    a,c=_lp_design(h,k)
    rhs=np.zeros((len(q),a.shape[0]))
    rhs[:,:2]=q[:,:,0,0]
    rhs[:,-2*(h-1)::2]=np.diagonal(q[:,1],axis1=-2,axis2=-1)[:,1:]
    rhs[:,-2*(h-1)+1::2]=np.diagonal(q[:,1],offset=1,axis1=-2,axis2=-1)
    results=[]
    for y in rhs:
        pair=[]
        for sign in [1,-1]:
            sol=linprog(c*sign,A_eq=a,b_eq=y,bounds=(0,None),method='highs',
                        options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if not sol.success:raise RuntimeError(sol.message)
            pair.append(sign*sol.fun)
        results.append(pair)
    return np.clip(results,0.,1.)
