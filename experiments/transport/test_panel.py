"""T4 must reuse the T2 per-row logic at identical random inputs."""
import unittest
import numpy as np
from experiments.transport.test_model import random_params
from experiments.transport.model import NeuralMap, audit_draws
from experiments.transport.panel_audit import draw_rng, block, stochastic


class TestPanel(unittest.TestCase):
    def test_match(self):
        for cap in (1.,7.):
            wt = random_params(seed=581)
            t = NeuralMap(wt)
            q = NeuralMap(wt,True)
            caps = np.full(q.steps,cap)
            rngs = lambda:[draw_rng('banknote',1201,i) for i in range(5)]
            g = rngs()
            x = g[1].normal(size=(41,q.d))
            exp = audit_draws(t,q,caps,x,g[2],g[3])
            got = block(t,q,caps,x,rngs())
            core = block(t,q,caps,x,rngs(),False)
            names = {'base':'base_ms','w8_mse':'weight_mse','static_mse':'stat_mse',
                     'post_hi':'post_upper','jac':'logjac'}
            for k,value in exp.items():
                target = names.get(k,k)
                np.testing.assert_allclose(value,got[target],rtol=0.,atol=2e-10)
                if target in core:
                    np.testing.assert_allclose(value,core[target],rtol=0.,atol=2e-10)
            self.assertLess(got['anchor_absdiff'].max(),1.e-10)
            self.assertEqual(bool(got['over'].sum()),cap==1.)

    def test_nearest_vs_bernoulli(self):
        # Uniform 0.5 reproduces nearest rounding except for exact half ties.
        class Midpoint:
            @staticmethod
            def random(shape):
                return np.full(shape,.5)
        student = NeuralMap(random_params(597),True)
        x = np.random.default_rng(576).normal(size=(52,3))
        cap = np.linspace(.7,2.,student.steps)
        alt = stochastic(student,x,cap,Midpoint())
        true = student.run(x,'nearest',cap,jac=False)[0]
        np.testing.assert_array_equal(alt,true)


if __name__ == '__main__':
    unittest.main()

