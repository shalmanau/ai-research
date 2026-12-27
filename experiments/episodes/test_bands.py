"""Independent path LP, exact finite-ensemble enumeration and stability tests."""
import itertools, unittest
import numpy as np
from scipy.optimize import linprog
from .bands import Bands,point,display_bands
from .test_runs import universe


def design(F,k):
    w=np.diagonal(F[:,1],offset=k-1,axis1=-2,axis2=-1)
    v=np.diagonal(F[:,1],offset=k,axis1=-2,axis2=-1)
    return np.c_[w,v],w.max(axis=1)


def direct(A,c,low,high):
    n=len(c); bounds=[]
    for sign in [1,-1]:
        res=linprog(sign*c,A_ub=np.vstack([A.T,-A.T]),b_ub=np.r_[high,-low],
                    A_eq=np.ones((1,n)),b_eq=[1.],method='highs')
        if res.status==2:return None
        assert res.success
        bounds.append(sign*res.fun)
    return np.array(bounds)


class BandTests(unittest.TestCase):
    def test_continuous(self):
        rng=np.random.default_rng(411)
        tested=bad=0
        for h in range(2,9):
            x,F=universe(h)
            for k in range(1,h+1):
                n=h-k+1
                A,c=design(F,k)
                for case in range(8):
                    p=rng.dirichlet(np.full(len(x),.25))
                    q=p@A
                    if case>=4:q=rng.random(2*n-1)
                    radius=rng.uniform(size=2*n-1)*(.0,.01,.05,.3,.0,.025,.05,.45)[case]
                    lo=np.maximum(q-radius,0.);hi=np.minimum(q+radius,1.)
                    sol=direct(A,c,lo,hi)
                    obj=Bands(k,lo[:n],hi[:n],lo[n:],hi[n:])
                    if sol is None:
                        with self.assertRaises(ValueError):obj.range()
                        bad+=1
                    else:
                        np.testing.assert_allclose(sol,obj.range(),rtol=0.,atol=2e-8)
                        if case==0:
                            np.testing.assert_allclose(sol,point(k,q[:n],q[n:]),rtol=0.,atol=2e-8)
                    tested+=1
        print('continuous',tested,'infeasible',bad)

    def test_rounded_sets(self):
        tables=0
        for h in range(2,7):
            x,F=universe(h)
            for m in (2,3):
                paths=np.array(list(itertools.combinations_with_replacement(range(len(x)),m)))
                for k in range(2,h+1):
                    A,c=design(F,k);n=h-k+1
                    moments=A[paths].sum(axis=1).astype(int)
                    event=c[paths].sum(axis=1).astype(int)
                    for bins in [1,2]:
                        shown=(2*moments*bins+m)//(2*m)
                        keys,inv=np.unique(shown,axis=0,return_inverse=True)
                        upper=np.zeros(len(keys),int)
                        lower=np.full(len(keys),m,int)
                        np.maximum.at(upper,inv,event)
                        np.minimum.at(lower,inv,event)
                        for row,l,u in zip(keys,lower,upper):
                            bounds=display_bands(k,row[:n],row[n:],m,bins).range()
                            self.assertEqual(bounds,(l,u))
                        tables+=len(keys)
        print('finite displays',tables)

    def test_sharp_constants(self):
        for n in [1,2,4,9,24,64,1000]:
            for k in [1,2,5,50]:
                delta=.01/n
                w=np.full(n,.4/n);v=np.full(n-1,.2/n)
                change=point(k,w+delta,v-delta)-point(k,w,v)
                ampl=np.array([2*min(k+1,n)-1,2*n-1])
                np.testing.assert_allclose(change,ampl*delta,atol=1.e-12)


if __name__=='__main__':unittest.main()

