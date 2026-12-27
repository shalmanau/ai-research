"""Small exact checks for logged-sample sampling risks."""
import unittest
from itertools import product
import numpy as np
from experiments.paths.offline import designs, pair_weight, estimate, ucenter


class LoggedRiskTest(unittest.TestCase):
    def test_proj(self):
        for basis,r in designs().values():
            np.testing.assert_allclose(basis.T @ basis, np.eye(32), atol=1e-14)
            self.assertTrue(1 <= r <= 32)
        np.testing.assert_allclose(designs()['dc'][0][:, 0], np.ones(32)/np.sqrt(32))

    def test_center(self):
        rng=np.random.default_rng(411)
        v=rng.normal(size=(5,128))
        d=abs(v[:,:,None]-v[:,None,:])
        np.testing.assert_allclose(ucenter(d).sum(axis=-1),0.,atol=2e-13)
        np.testing.assert_allclose(ucenter(ucenter(d)),ucenter(d),atol=1e-14)

    def test_discrete(self):
        # Four equally likely outcomes, labeled by two Bernoulli coordinates.
        # Enumerate 4^4 iid logs with replacement and *all* m=2 outputs.
        atoms=np.array(list(product([-1,1],repeat=2)))
        for g in [np.array([.5,.5,.5,.5]), np.array([-3.,1.,9.,.1]),
                  np.array([3.,0.,0.,3.]), atoms[:,0], atoms[:,1]]:
            delta=np.abs(g[:,None]-g)
            iid=delta.mean()/4
            for r in [1,2]:
                allowed=(atoms[:,None,:r]!=atoms[None,:,:r]).all(axis=-1)
                # Independent integral over the support between ordered atoms.
                ys=np.unique(g)
                targets=(g[:,None]<=ys).mean(0)
                cdfs=np.array([.5*((g[i]<=ys).astype(float)+(g[j]<=ys))
                               for i,j in zip(*np.where(allowed))])
                risk=(((cdfs-targets)**2).mean(0)[:-1]*np.diff(ys)).sum()
                logs=[]
                for selected in product(range(4),repeat=4):
                    w=pair_weight(atoms[list(selected)], 2, (np.eye(2),r))
                    d=delta[np.ix_(selected,selected)]
                    e=estimate(d,w,2)
                    if r==1:
                        np.testing.assert_allclose(e[1], .5*(d*(w==0)).sum()/12, atol=1e-14)
                    logs.append(e)
                np.testing.assert_allclose(np.mean(logs,axis=0), [iid,risk,risk], atol=2e-13)

    def test_shapes(self):
        with self.assertRaises(ValueError):
            ucenter(np.zeros((3,3)))
        with self.assertRaises(ValueError):
            pair_weight(np.zeros((4,4)),1,(np.eye(4),1))


if __name__=='__main__':
    unittest.main()
