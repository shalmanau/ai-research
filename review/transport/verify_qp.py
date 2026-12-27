"""Finite quadratic programs for independent validation of the phase objective."""
import csv
from pathlib import Path
import time
import clarabel
import numpy as np
from scipy import sparse as sp

HERE=Path(__file__).parent
BETA=(.25,1.,3.,5.9,6.,6.1,10.,40.,128.,1000.)


def solve(P,q,eq,rhs,ineq,upper):
    cones=[]
    if eq is not None:
        A=sp.vstack([eq,ineq])
        b=np.r_[rhs,upper]
        cones.append(clarabel.ZeroConeT(len(rhs)))
    else:
        A,b=ineq,upper
    cones.append(clarabel.NonnegativeConeT(len(upper)))
    s=clarabel.DefaultSettings()
    s.verbose=False
    s.max_threads=1
    s.tol_feas=1e-10
    s.tol_gap_abs=1e-10
    s.tol_gap_rel=1e-10
    solver=clarabel.DefaultSolver(sp.triu(P).tocsc(),q,A.tocsc(),b,cones,s)
    result=solver.solve()
    if str(result.status) not in ("Solved","AlmostSolved"):
        raise ValueError(result)
    return np.array(result.x),str(result.status)


def phase(n):
    t=(np.arange(n)+.5)/n
    d=sp.coo_matrix((np.ones(n),(np.arange(n),(np.arange(n)+1)%n)),shape=(n,n)).tocsr()
    return t,n*(d-sp.eye(n))


def primal(n,beta):
    t,d=phase(n)
    k=np.arange(-2,4)
    m=len(k)
    eye=sp.eye(n)
    z=sp.csr_matrix((n,n))
    total=sp.kron(eye,np.ones((1,m)))
    moment=sp.kron(eye,k[None,:])
    aeq=sp.bmat([[total,z],[moment,-d]],format="csc")
    beq=np.r_[np.ones(n),t]
    aub=sp.hstack([-sp.eye(n*m),sp.csr_matrix((n*m,n))])
    bub=np.zeros(n*m)
    cost=np.abs(k[None,:]-t[:,None])*.5
    obj=np.r_[cost.ravel(),np.zeros(n)]
    P=sp.diags(np.r_[np.zeros(n*m),np.full(n,2*beta)])
    x,status=solve(P,obj,aeq,beq,aub,bub)
    w=x[:n*m].reshape(n,m)
    p=x[n*m:]
    residual=max(float(-w.min()),float(abs(w.sum(axis=1)-1).max()),
                 float(abs((np.roll(p,-1)-p)*n-(w@k-t)).max()),0.)
    return dict(primal=float((w*cost).sum()/n+beta*(p@p)/n),p_status=status,p_err=residual,
                mean_square=float(p@p/n),distant_mass=float(w[:,(k<0)|(k>1)].sum()/n))


def dual(n,beta):
    t,d=phase(n)
    eye=sp.eye(n)
    z=sp.csr_matrix((n,n))
    aub=sp.bmat([[-sp.diags(t),eye],[sp.diags(1-t),eye],[eye,z],[-eye,z]],format="csc")
    bub=np.r_[np.zeros(n),1-t,np.ones(n),np.zeros(n)]
    obj=np.r_[np.zeros(n),-np.ones(n)]
    P=sp.block_diag((d.T@d/(2*beta),z))
    x,status=solve(P,obj,None,None,aub,bub)
    a=x[:n]
    b=x[n:]
    residual=max(0.,float(-a.min()),float(a.max()-1),
                 float(np.max(b-np.minimum(a*t,(1-a)*(1-t)))))
    derivative=n*(a-np.roll(a,1))
    value=np.mean(b-derivative**2/(4*beta))
    return dict(dual=float(value),d_status=status,d_err=residual)


def theory(beta):
    c=min(.5,(3/(4*beta))**(1/3))
    value=1/8+beta/720 if beta<=6 else 1/6-3*c*c/10+c**3/3
    return dict(limit=value,square_limit=4*c**5/15-4*c**6/9)


def main():
    rows=[]
    for n in (128,512,1024):
        for beta in BETA:
            start=time.perf_counter()
            r=dict(n=n,beta=beta,**primal(n,beta),**dual(n,beta),**theory(beta))
            r["gap"]=abs(r["primal"]-r["dual"])
            r["limit_error"]=abs(r["primal"]-r["limit"])
            r["ok"]=(max(r["p_err"],r["d_err"],r["gap"])<=1e-6 and
                     r["limit_error"]<=(1+beta)/n**2+1e-6)
            r["seconds"]=time.perf_counter()-start
            rows.append(r)
            print(r,flush=True)
            with (HERE/"qp_results.csv").open("w",newline="") as file:
                writer=csv.DictWriter(file,fieldnames=r.keys())
                writer.writeheader()
                writer.writerows(rows)
    assert all(r["ok"] for r in rows)


if __name__=="__main__":main()
