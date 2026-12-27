"""Constrained projection and exact optimization under interval measurement error.
The radius specifies a sensitivity analysis. It is not a confidence level.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from .runs import repair

def solve(c,A,b,E,e):
    return linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=e,bounds=(0,None),method='highs',
                   options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})

class RunPolytope:
    """A unit source-to-sink run-flow polytope, with one column per possible run."""
    def __init__(self,h,k):
        self.h=h;self.k=k
        keys=[(b,i,j) for b in (0,1) for i in range(h) for j in range(i,h)]
        b,i,j=self.keys=tuple(np.array(z) for z in zip(*keys))
        self.n=len(keys)
        self.lengths=j-i+1
        self.single=i==j
        def incidence(mark):
            src=np.where(i==0,0,1+2*(i-1)+b)
            dst=np.where((j==h-1)|mark,-1,1+2*j+(1-b))
            # Source row, followed by two vertices per interior boundary. The sink is implicit.
            return sparse.csr_matrix((src==np.arange(2*h-1)[:,None]).astype(float)-
                                     (dst==np.arange(2*h-1)[:,None]).astype(float))
        # A maps maximal-run masses to interval probabilities.
        self.A=sparse.csr_matrix(((i<=i[:,None])&(j>=j[:,None])&(b==b[:,None])).astype(float))
        self.E=incidence(np.zeros(self.n,bool))
        self.e=np.r_[1.,np.zeros(2*h-2)]
        hazard=(b==1)&(self.lengths>=k)
        self.design=[]
        for hit in [False,True]:
            valid=(hazard|(j<h-1)) if hit else ~hazard
            sub=incidence(hazard)[1:,valid] if hit else self.E[1:,valid]
            keep=np.flatnonzero(valid)
            link=sparse.eye(self.n,format='csr')[:,keep]
            joint=sparse.block_diag([self.E,sub],format='csr')
            cap=sparse.hstack([-sparse.eye(self.n),link],format='csr')
            goal=-np.r_[np.zeros(self.n),(i[valid]==0).astype(float)]
            self.design.append((goal,cap,joint,np.r_[self.e,np.zeros(sub.shape[0])]))
        self._qp=None
    def measured(self,q):return q[self.keys]
    def minimum_slack(self,q,move_singletons=False):
        y=self.measured(q)
        d=np.ones(self.n) if move_singletons else (~self.single).astype(float)
        rows=sparse.vstack([sparse.hstack([sign*self.A,-d[:,None]]) for sign in [1,-1]])
        eq=sparse.hstack([self.E,sparse.csr_matrix((self.E.shape[0],1))])
        sol=solve(np.r_[np.zeros(self.n),1.],rows,np.r_[y,-y],eq,self.e)
        if not sol.success:raise RuntimeError(sol.message)
        return max(0.,sol.fun)
    def identified(self,q,radius=0.,max_len=None,move_singletons=False):
        """Maximize flow reaching the first marked edge and flow avoiding every marked edge.
        The total flow is now itself unknown, subject to the supplied probability bands.
        """
        use=np.ones(self.n,bool) if max_len is None else self.lengths<=max_len
        y=self.measured(q)[use]
        r=radius*np.where(self.single[use] & (not move_singletons),0.,1.)
        ma=self.A[use]
        terms=np.r_[np.zeros(self.n),y+r,r-y]
        result=[]
        for goal,cap,joint,rhs in self.design:
            empty=sparse.csr_matrix((2*len(y),len(goal)-self.n))
            mat=sparse.vstack([cap,sparse.hstack([sparse.vstack([ma,-ma]),empty])])
            sol=solve(goal,mat,terms,joint,rhs)
            if not sol.success:raise RuntimeError(sol.message)
            result.append(-sol.fun)
        return np.clip([1.-result[0],result[1]],0.,1.)
    def reference_project(self,q):
        """Independent conic QP in maximal-run masses instead of interval coordinates."""
        import clarabel
        y=self.measured(q)
        idx=self.single&(self.keys[0]==1)
        # Introduce q' explicitly to keep a diagonal quadratic term. q'=A f.
        eye=sparse.eye(self.n)
        mat=sparse.vstack([sparse.hstack([self.E,sparse.csr_matrix((len(self.e),self.n))]),
                           sparse.hstack([self.A[idx],sparse.csr_matrix((idx.sum(),self.n))]),
                           sparse.hstack([self.A,-eye]),
                           sparse.hstack([-eye,sparse.csr_matrix(eye.shape)])],format='csc')
        rhs=np.r_[self.e,y[idx],np.zeros(2*self.n)]
        P=sparse.diags(np.r_[np.zeros(self.n),np.ones(self.n)],format='csc')
        cones=[clarabel.ZeroConeT(len(rhs)-self.n),clarabel.NonnegativeConeT(self.n)]
        params=clarabel.DefaultSettings()
        params.verbose=False;params.max_threads=1
        params.tol_gap_abs=1.e-11;params.tol_gap_rel=1.e-12;params.tol_feas=1.e-10
        result=clarabel.DefaultSolver(P,np.r_[np.zeros(self.n),-y],mat,rhs,cones,params).solve()
        if str(result.status) not in ('Solved','AlmostSolved'):
            raise RuntimeError(str(result.status))
        out=np.zeros_like(q)
        out[self.keys]=np.array(result.x[self.n:])
        ix=np.arange(self.h)
        out[:,ix,ix]=q[:,ix,ix]
        clean=repair(out[None])[0]
        if np.max(np.abs(clean-out))>2.e-5:raise ValueError('inaccurate conic QP')
        return clean

    def project(self,q):
        """L2 projection of interval probabilities keeping all singleton probabilities fixed."""
        import osqp
        target=self.measured(q)
        if self._qp is None:
            # D is the inverse of A: a signed second difference.
            keymap={k:l for l,k in enumerate(zip(*self.keys))}
            D=sparse.lil_matrix((self.n,self.n))
            for u,(b,i,j) in enumerate(zip(*self.keys)):
                for di,dj in [(0,0),(-1,0),(0,1),(-1,1)]:
                    v=keymap.get((b,i+di,j+dj))
                    if v is not None:D[u,v]=1. if di+dj==0 else -1.
            D=D.tocsr()
            assert (D@self.A-sparse.eye(self.n)).nnz==0
            # Include only one color for singletons as flow conservation fixes the complement.
            singles=self.single&(self.keys[0]==1)
            M=sparse.vstack([D,self.E@D,sparse.eye(self.n,format='csr')[singles]],format='csc')
            self._qp=osqp.OSQP()
            self._qp.setup(P=sparse.eye(self.n,format='csc'),q=-target,A=M,
                           l=np.r_[np.zeros(self.n),self.e,target[singles]],
                           u=np.r_[np.full(self.n,np.inf),self.e,target[singles]],
                           eps_abs=1.e-8,eps_rel=1.e-8,verbose=False,polishing=True,max_iter=40000)
        else:
            singles=self.single&(self.keys[0]==1)
            self._qp.update(q=-target,
                            l=np.r_[np.zeros(self.n),self.e,target[singles]],
                            u=np.r_[np.full(self.n,np.inf),self.e,target[singles]])
        sol=self._qp.solve(raise_error=False)
        if sol.info.status_val not in [1,2]:
            print('OSQP fallback to Clarabel',sol.info.status,flush=True)
            return self.reference_project(q)
        out=np.zeros_like(q)
        out[self.keys]=sol.x
        ix=np.arange(self.h)
        out[:,ix,ix]=q[:,ix,ix]
        # Eliminate sub-micro numerical errors only, and record a check on that displacement.
        clean=repair(out[None])[0]
        if np.max(np.abs(clean-out))>2.e-5:raise ValueError('inaccurate QP')
        return clean
