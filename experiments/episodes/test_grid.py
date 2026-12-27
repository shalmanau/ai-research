"""Brute-force tests of fixed-threshold release."""
import unittest
from itertools import combinations_with_replacement
import numpy as np
from experiments.episodes import quant as q, grid as g
from experiments.episodes.test_quant import brute


class GridTest(unittest.TestCase):
    def test_limit(self):
        for n in range(1,10):
            c=np.array([p for p in combinations_with_replacement(range(-1,n),n)
                        if all(x<=i for i,x in enumerate(p))])
            for k in range(1,8):
                req=g.requirements(c,k)
                self.assertEqual(req[:,0].max(),n//2+1)
                self.assertEqual(req[:,1].max(),max(0,min(k-1,n-2)))
                t=n//2+1
                r=t+max(0,min(k-1,n-2))
                x=g.construct(c,k,r,t)
                self.assertTrue(q.check(x,k,r).all())
                np.testing.assert_array_equal(q.frontiers(x,k,t)[0],c)
                fixed,free=g.minimal(req)
                self.assertTrue((fixed>=free).all())
                self.assertTrue((free<=r).all())
                np.testing.assert_array_equal(g.capacity(req,7,2),fixed<=7)

    def test_exact_costs(self):
        rng=np.random.default_rng(411)
        total=bad=0
        for h in range(1,6):
            for k in range(1,h+1):
                m=4
                x,l,u=brute(h,k,m)
                use=rng.choice(len(x),min(len(x),50),replace=False)
                x,l,u=x[use],l[use],u[use]
                for r in range(1,4):
                    xt,lt,ut=brute(h,k,r)
                    cost=np.maximum.reduce([
                        abs(m*xt[:,None]-r*x).max(-1),
                        abs(m*lt[:,None]-r*l).max(-1),
                        abs(m*ut[:,None]-r*u).max(-1)])
                    for source_t in range(1,m+1):
                        c=q.frontiers(x,k,source_t)[0]
                        req=g.requirements(c,k)
                        for t in range(1,r+1):
                            agree=(((lt[:,None]>=t)==(l>=source_t)).all(-1)&
                                   ((ut[:,None]>=t)==(u>=source_t)).all(-1))
                            real=agree.any(0)
                            self.assertTrue((g.capacity(req,r,t)==real).all())
                            w=g.encode(x,k,m,r,source_t,t)
                            np.testing.assert_array_equal(w[:,0]>=0,real)
                            self.assertTrue((w[~real]==-1).all())
                            self.assertTrue(q.check(w[real],k,r).all())
                            self.assertTrue(q.check(g.construct(c,k,r,t)[real],k,r).all())
                            lp,up=q.all_bounds(w[real],k,r)
                            np.testing.assert_array_equal(lp>=t,l[real]>=source_t)
                            np.testing.assert_array_equal(up>=t,u[real]>=source_t)
                            score=np.maximum.reduce([
                                abs(m*w[real]-r*x[real]).max(-1),
                                abs(m*lp-r*l[real]).max(-1),
                                abs(m*up-r*u[real]).max(-1)])
                            truth=np.where(agree,cost,m*r+1).min(0)
                            np.testing.assert_array_equal(score,truth[real])
                            total+=len(real)
                            bad+=int(sum(~real))
        print('Exhaustive threshold-constrained releases',total,'infeasible',bad)


if __name__=='__main__':unittest.main()
