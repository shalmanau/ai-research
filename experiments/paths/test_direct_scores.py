"""Small independent checks of S3 energy calculations."""
import unittest
from itertools import product
import numpy as np
from experiments.paths.direct_scores import direct_risk, selfdist, crossdist


class TestRisk(unittest.TestCase):
    def test_brute(self):
        for d in (1, 7):
            rng = np.random.default_rng(515)
            x = rng.integers(-2,4,(3,6,9,d)).astype(float)
            y = rng.integers(-2,4,(24,d)).astype(float)
            m = x.shape[2]
            iid, risk, variance = direct_risk(x, y)

            def cost(u,v):
                return np.abs(u[:, None, :]-v).mean()
            yy = cost(y,y)*len(y)/(len(y)-1)
            np.testing.assert_allclose(iid, .5*yy/m)
            for i, pattern in enumerate(x):
                pair_cost = []
                for r, group in enumerate(pattern):
                    expected = cost(group,y)-.5*cost(group,group)-.5*yy
                    self.assertAlmostEqual(risk[i,r],expected)
                    pair_cost.extend(cost(group,other)-cost(group,group)
                                     for j,other in enumerate(pattern) if j!=r)
                self.assertAlmostEqual(variance[i],.5*np.mean(pair_cost))

    def test_exact_binary(self):
        # Finite enumerations of three dependent binary draws, independent references.
        x = np.asarray(list(product([0.,1.],repeat=3)))[None,:,:,None]
        y = np.asarray(list(product([0.,1.],repeat=5)))[:,:,None]
        values = [direct_risk(x,v) for v in y]
        self.assertAlmostEqual(np.mean([v[0] for v in values]),1/12)
        avg = np.mean([v[1] for v in values],axis=0)
        np.testing.assert_allclose(avg,(x.mean(axis=(2,3))-.5)**2)
        self.assertEqual(selfdist(np.ones(7)),0.)
        np.testing.assert_equal(crossdist(np.ones(3),np.ones(7)),np.zeros(3))


if __name__ == '__main__':
    unittest.main()

