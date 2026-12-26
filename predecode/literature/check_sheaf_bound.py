"""Verify the deterministic cap on relative frame disagreement, using no corpora or model weights."""
import numpy as np
from check_sheaf import polar,coboundary


def fix(A):
    a=A.copy()
    i=np.arange(len(a))
    a[i,i]=0
    return a/np.sqrt((a*a).sum()/len(a))


def gap(A):
    inc=coboundary([A],[A])
    vals=np.linalg.eigvalsh(inc.T@inc)
    assert abs(vals[0])<1e-12
    return float(vals[1]),int(np.count_nonzero(abs(vals)<1e-10))


def residual(A,B,U):
    return np.linalg.norm(A@U[None]-U[:,None]@B)/np.sqrt(2)


def main():
    rng=np.random.default_rng(1284)
    n,d=6,3
    eye=np.eye(d)
    R=polar(rng.standard_normal((n,d,d)))
    pair=lambda M,Q: Q[:,None].swapaxes(-1,-2)@M@Q[None]
    gen=lambda: rng.standard_normal((n,n,d,d))
    def sym(X):return X+X.transpose(1,0,3,2)
    a=fix(sym(gen()))
    scalar=fix(sym(gen()[:,:,:1,:1])*eye)
    # A complete graph of independently rotated edges is allowed to be frustrated.
    rotations=polar(gen())
    for i in range(n):
        for j in range(i):
            rotations[i,j]=rotations[j,i].T
    for name,A,nullity in (("general",a,1),("scalar",scalar,d*d),
                            ("vertex-gauge",pair(scalar,R),d*d),
                            ("independent-edge-rotations",rotations*scalar[...,0,0,None,None],1)):
        mu,p=gap(A)
        print(name,"nullity",p,f"gap={mu:.7f}")
        assert p==nullity
    num=0
    worst=0
    for noise in (0.,.001,.01,.1,.5):
        perturb=np.zeros_like(a) if noise==0 else noise*fix(sym(gen()))
        b=fix(pair(a,R)+perturb)
        mu=max(gap(a)[0],gap(b)[0])
        nu=residual(a,b,R)
        for t in (0.,.01,.1,.5,2.0):
            for _ in range(10):
                U=polar(R+t*rng.standard_normal(R.shape))
                U*=rng.choice([-1,1])
                z=U@R.swapaxes(-1,-2)
                rhs=(residual(a,b,U)+nu)**2/mu
                lhs=np.linalg.norm(z-np.mean(np.trace(z,axis1=-2,axis2=-1))/d*eye)**2
                discrepancy=min(np.linalg.norm(U-sign*R)**2 for sign in (-1,1))
                overlap=abs((U*R).sum())/(n*d)
                assert abs(lhs-n*d*(1-overlap**2))<1e-12
                assert lhs<=rhs+1e-12 and discrepancy<=2*lhs+1e-12
                if rhs>1e-14:worst=max(worst,lhs/rhs)
                num+=1
        print(f"noise={noise:.3f} gap={mu:.7f} Etruth={nu**2:.8g} "
              f"minimum_overlap_if_as_good={np.sqrt(max(0.,1-4*nu**2/(n*d*mu))):.7f}")
    print(f"verified {num} pairs, maximum lhs/rhs={worst:.7f}")


if __name__=="__main__":main()
