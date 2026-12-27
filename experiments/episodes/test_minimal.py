"""Try to refute sufficiency with path LPs and necessity by testing every witness."""
import unittest
import numpy as np
from scipy.optimize import linprog
from .test_runs import universe
from .bounds import sharp_full
from .minimal import minimal_bounds,required,distinguishing_laws,_linear


def empirical(x):
    h=x.shape[-1]
    out=np.zeros((2,h,h))
    for i in range(h):
        for b in (0,1):
            out[b,i,i:]=np.logical_and.accumulate(x[:,i:]==b,axis=1).mean(0)
    return out


def lp(flags,q,k,keep):
    A=flags[:,keep].T
    event=np.diagonal(flags[:,1],offset=k-1,axis1=-2,axis2=-1).max(1)
    out=[]
    for sgn in (1,-1):
        sol=linprog(sgn*event,A_eq=np.vstack([np.ones(len(flags)),A]),
                    b_eq=np.r_[1.,q[keep]],bounds=(0,None),method='highs')
        assert sol.success
        out.append(sgn*sol.fun)
    return np.array(out)


class MinimalTests(unittest.TestCase):
    def test_sufficiency(self):
        rng=np.random.default_rng(411)
        for h in range(2,11):
            x,F=universe(h)
            for k in range(2,h+1):
                keep=required(h,k)
                for n in (5,23,2000):
                    q=empirical(x[rng.integers(len(x),size=n)])
                    actual=minimal_bounds(np.where(keep,q,np.nan)[None],k)[0]
                    exact=lp(F,q,k,keep)
                    full=lp(F,q,k,np.triu(np.ones_like(q,dtype=bool)))
                    np.testing.assert_allclose(actual,full,atol=1.e-9)
                    np.testing.assert_allclose(exact,full,atol=1.e-9)

    def test_necessity(self):
        count=0
        for h in range(2,19):
            for k in range(2,h+1):
                for b,i,j in zip(*np.nonzero(required(h,k))):
                    if i==j:continue
                    a,c=distinguishing_laws(h,k,b,i,j)
                    qa,qc=map(empirical,(a,c))
                    diff=qa!=qc
                    self.assertTrue(diff[b,i,j])
                    self.assertEqual(diff.sum(),1+int(j==i+1))
                    ba,bc=sharp_full(np.stack([qa,qc]),k)
                    self.assertTrue(np.max(np.abs(ba-bc))>=1/3-1.e-9,(h,k,b,i,j,a,c,ba,bc))
                    if h<=8:
                        x,F=universe(h)
                        full=np.triu(np.ones_like(qa,dtype=bool))
                        np.testing.assert_allclose(ba,lp(F,qa,k,full),atol=1.e-9)
                        np.testing.assert_allclose(bc,lp(F,qc,k,full),atol=1.e-9)
                    count+=1
        print('distinguishing pairs',count)

    def test_cancellation(self):
        for h in range(5,37):
            for k in range(2,(h-1)//2+1):
                _linear(h,k)

if __name__=='__main__':unittest.main()
