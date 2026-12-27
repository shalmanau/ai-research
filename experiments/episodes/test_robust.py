"""Cross-check noisy flow LPs using no graph, just all outcomes."""
import unittest
import numpy as np
from scipy.optimize import linprog
from .runs import flows
from .robust import RunPolytope
from .test_runs import universe

class TestRobust(unittest.TestCase):
    def test_slack_bounds_and_projection(self):
        rng=np.random.default_rng(815)
        for h in range(3,8):
            x,F=universe(h)
            p=rng.random(len(x));p/=p.sum()
            q=np.einsum('n,nbij->bij',p,F)
            for k in [2,h-1,h]:
                g=RunPolytope(h,k)
                np.testing.assert_allclose(g.project(q),q,atol=2.e-6)
                fd=flows(q[None])[0][g.keys]
                np.testing.assert_allclose(g.A@fd,q[g.keys],atol=1.e-10)
                a=F[(slice(None),)+g.keys].T
                goal=np.diagonal(F[:,1],offset=k-1,axis1=-2,axis2=-1).max(1)
                raw=q.copy()
                raw[g.keys]=np.clip(q[g.keys]+rng.normal(0.,.065,g.n)*(~g.single),0,1)
                projected=g.project(raw)
                flows(projected[None])
                self.assertLessEqual(np.linalg.norm(raw-projected),np.linalg.norm(raw-q)+1e-6)
                for move in [False,True]:
                    y=raw[g.keys]
                    d=np.where((not move)&g.single,0.,1.)
                    mat=np.r_[a,-a]
                    b=np.r_[y,-y]
                    obj=np.r_[np.zeros(len(x)),1.]
                    minfit=linprog(obj,A_ub=np.c_[mat,-np.r_[d,d]],b_ub=b,
                               A_eq=[1-obj],b_eq=[1],bounds=(0,None),method='highs')
                    self.assertTrue(minfit.success)
                    slack=g.minimum_slack(raw,move)
                    self.assertAlmostEqual(minfit.fun,slack,places=7)
                    for maxlen in [2,h]:
                        use=g.lengths<=maxlen
                        keep=np.r_[use,use]
                        result=g.identified(raw,slack+.02,maxlen,move)
                        expected=[]
                        for sign in [1,-1]:
                            fit=linprog(sign*goal,A_ub=mat[keep],b_ub=(b+np.r_[d,d]*(slack+.02))[keep],
                                        A_eq=[np.ones(len(x))],b_eq=[1],bounds=(0,None),method='highs')
                            self.assertTrue(fit.success)
                            expected.append(sign*fit.fun)
                        np.testing.assert_allclose(expected,result,atol=2e-7)
if __name__=='__main__':unittest.main()
