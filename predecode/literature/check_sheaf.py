"""Verify the AE spectral operator against a cellular sheaf incidence matrix."""
from pathlib import Path
import os,sys
for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
from scipy.linalg import block_diag
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"geometry"))
from blocks import coordinates, spectral, polar


def coboundary(A,B):
    n,_,d,_=A[0].shape
    g=d*d
    out=[]
    for a0,b0 in zip(A,B):
        a,b=a0.copy(),b0.copy()
        idx=np.arange(n)
        a[idx,idx]=0
        b[idx,idx]=0
        a/=np.sqrt((a*a).sum()/n)
        b/=np.sqrt((b*b).sum()/n)
        for i in range(n):
            for j in range(n):
                if i==j: continue
                row=np.zeros((g,n*g))
                # C-order. vec(X B)=(I x B^T)vec(X), vec(A X)=(A x I)vec(X).
                row[:,g*i:g*(i+1)]=-np.kron(np.eye(d),b[i,j].T)
                row[:,g*j:g*(j+1)]= np.kron(a[i,j],np.eye(d))
                out.append(row)
    return np.concatenate(out,axis=0)/np.sqrt(2)


def main():
    rng=np.random.default_rng(921)
    n,d,T=6,3,2
    for case in ("exact","wrong-permutation","isotropic"):
        Q=polar(rng.standard_normal((n,d,d)))
        A,B=[],[]
        for _ in range(T):
            a=rng.standard_normal((n,n,d,d))
            if case=="isotropic":a=a[:,:,:1,:1]*np.eye(d)
            a+=a.transpose(1,0,3,2).copy()
            b=Q[:,None].swapaxes(-1,-2)@a@Q[None]
            if case=="wrong-permutation":
                p=np.array([1,0,2,3,4,5])
                b=b[p][:,p]
            A.append(a)
            B.append(b)
        R=coboundary(A,B)
        G,D=coordinates(A,B)
        H=block_diag(*D)
        discrepancy=np.max(np.abs(R.T@R-(H-G)))
        assert discrepancy<2e-6
        e,v=np.linalg.eigh(H.astype("d"))
        J=(v*(1/np.sqrt(e)))@v.T
        eig=np.linalg.eigvalsh(J@R.T@R@J)
        x,lam=spectral(G,D)
        gap=abs(lam+eig[0]-1)
        assert gap<2e-5
        kernel_dim=int((abs(eig)<1e-8).sum())
        assert kernel_dim=={"exact":1,"wrong-permutation":0,"isotropic":d*d}[case]
        print(case, f"max_abs_incidence_error={discrepancy:.3g} normalized_min={eig[0]:.9g} "
              f"nullity={kernel_dim} normalized_extremum_error={gap:.3g}")
        if case=="exact":
            fitted=polar(x.reshape(n,d,d))
            rel=min(np.linalg.norm(fitted-sign*Q) for sign in (-1,1))/np.linalg.norm(Q)
            assert rel<1e-4
            print(f"relative_rotation_error_up_to_global_sign={rel:.3g}")


if __name__=="__main__":main()
