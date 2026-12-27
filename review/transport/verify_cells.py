"""Sparse independent primal and coefficient LPs on a phase period."""
from pathlib import Path
import csv
import time

import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog

HERE=Path(__file__).parent
BUDGETS=(0.,.00025,.001,.003,.006,1/96,.012,.02,.027,1/32,.05)
OPTIONS={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9}


def phase(n):
    t=(np.arange(n)+.5)/n
    d=sp.coo_matrix((np.ones(n),(np.arange(n),(np.arange(n)+1)%n)),shape=(n,n)).tocsr()
    return t,n*(d-sp.eye(n))


def primal(n,h,width=2):
    t,deriv=phase(n)
    k=np.arange(-width,width+2)
    m=len(k)
    eye=sp.eye(n)
    z=sp.csr_matrix((n,n))
    v=sp.csr_matrix((n,n*m))
    unit=sp.csr_matrix(np.ones((1,n)))
    total=sp.kron(eye,np.ones((1,m)))
    moment=sp.kron(eye,k[None,:])
    aeq=sp.bmat([[total,z,z],[moment,-deriv,z]],format="csr")
    beq=np.r_[np.ones(n),t]
    aub=sp.bmat([[v,eye,-eye],[v,-eye,-eye],
                 [sp.csr_matrix((1,n*m)),sp.csr_matrix((1,n)),unit]],format="csr")
    bub=np.r_[np.zeros(2*n),n*h]
    obj=np.r_[np.abs(k[None,:]-t[:,None]).ravel()*.5,np.zeros(2*n)]
    bounds=[(0,None)]*(n*m)+[(None,None)]*n+[(0,None)]*n
    sol=linprog(obj,A_ub=aub,b_ub=bub,A_eq=aeq,b_eq=beq,bounds=bounds,
                method="highs-ds",options=OPTIONS)
    if not sol.success:raise RuntimeError(sol.message)
    w=sol.x[:n*m].reshape(n,m)
    p=sol.x[n*m:n*m+n]
    residual=max(float(-w.min()),float(abs(w.sum(axis=1)-1).max()),
                 float(abs((np.roll(p,-1)-p)*n-(w@k-t)).max()),float(abs(p).mean()-h),0.)
    return dict(primal=sol.fun/n,primal_infeasibility=residual,movement=abs(p).mean(),
                distant_mass=w[:,(k<0)|(k>1)].sum()/n)


def dual(n,h):
    t,deriv=phase(n)
    eye=sp.eye(n)
    z=sp.csr_matrix((n,n))
    v=sp.csr_matrix((n,1))
    unit=sp.csr_matrix(-np.ones((n,1)))
    aub=sp.bmat([[-sp.diags(t),eye,v],[sp.diags(1-t),eye,v],
                 [deriv,z,unit],[-deriv,z,unit]],format="csr")
    bub=np.r_[np.zeros(n),1-t,np.zeros(2*n)]
    obj=np.r_[np.zeros(n),-np.ones(n),n*h]
    bounds=[(0,1)]*n+[(0,None)]*n+[(0,None)]
    sol=linprog(obj,A_ub=aub,b_ub=bub,bounds=bounds,method="highs-ds",options=OPTIONS)
    if not sol.success:raise RuntimeError(sol.message)
    a=sol.x[:n]
    b=sol.x[n:2*n]
    L=sol.x[-1]
    residual=max(0.,float(-a.min()),float(a.max()-1),float(-L),
                 float(np.max(b-np.minimum(a*t,(1-a)*(1-t)))),
                 float(n*abs(a-np.roll(a,1)).max()-L))
    return dict(dual=-sol.fun/n,dual_infeasibility=residual,slope=L)


def theory(h):
    if h<=1/96:return 1/6-(12*h)**(2/3)/8+h
    if h<=1/32:return 5/32-h
    return 1/8


def main():
    outcomes=[]
    selections=[(n,h,2) for n in (128,512,1024) for h in BUDGETS]
    selections.extend((512,h,5) for h in (0.,.003,.02,.05))
    for n,h,width in selections:
        start=time.perf_counter()
        ans=dict(n=n,budget=h,width=width,**primal(n,h,width),**dual(n,h),limit=theory(h))
        ans["duality_error"]=abs(ans["primal"]-ans["dual"])
        ans["limit_error"]=abs(ans["limit"]-ans["primal"])
        ans["ok"]=(max(ans["primal_infeasibility"],ans["dual_infeasibility"],
                       ans["duality_error"])<=1e-7 and ans["limit_error"]<=3/n**2+1e-7)
        ans["seconds"]=time.perf_counter()-start
        outcomes.append(ans)
        print(ans,flush=True)
        with (HERE/"cell_results.csv").open("w",newline="") as file:
            csvout=csv.DictWriter(file,fieldnames=outcomes[0].keys())
            csvout.writeheader()
            csvout.writerows(outcomes)
    assert all(r["ok"] for r in outcomes)


if __name__=="__main__":main()
