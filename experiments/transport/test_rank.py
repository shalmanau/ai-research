"""Invariant tests for T3 with synthetic networks only."""
import unittest
import numpy as np
from experiments.transport.rank import (
    F, I, L, back_shifted, deployed, grid, permute, direct, noise, rounded,
    FiniteSampler, NeuralMap, Flow, report, FORMATS
)
from transport import initial_weights


class RankTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(31241)
        weights = initial_weights(3, 8, self.rng)
        self.proxy = NeuralMap(weights, True, steps=6)
        self.caps = np.full(6, 2.)
        self.finite = FiniteSampler(Flow(weights, 6), self.caps)
        self.x = self.rng.normal(size=(13, 3))
        self.x[0, 0] = 33.
        self.ranks = self.rng.integers(0, L, (6, 13, self.proxy.dim), dtype=np.uint16)

    def test_permutation(self):
        for size in (2, 4, 8, 16, 32, 64):
            j = np.arange(size, dtype=I)[None, :]
            g = np.arange(-129*size, 129*size+1, dtype=I)[:, None]
            m, d = permute(g, j, size)
            all_d = np.arange(1-size, size, 2)
            np.testing.assert_array_equal(np.sort(d, axis=1), np.broadcast_to(all_d, d.shape))
            np.testing.assert_array_equal(m, direct(g, d, size))
            np.testing.assert_array_equal(m-d/(2*size), (g+j+.5)/size-.5)
            np.testing.assert_array_equal(np.clip(m,-127,127),
               np.clip(np.floor(g/size+d/(2*size)+.5),-127,127))
        z = np.arange(-31, 32, dtype=F) / F(2*L)
        np.testing.assert_array_equal(grid(z, F(1)), np.ceil(z*L))

    def test_deploy(self):
        f, x, ranks = self.finite, self.x, self.ranks
        full, clipped, d = deployed(f, x, ranks, trace=True)
        self.assertTrue(clipped[0])
        self.assertTrue(np.all((d % 2 == 1) & (np.abs(d) < L)))
        actual = deployed(f, x, offsets=d)[0]
        np.testing.assert_array_equal(full.view('u4'), actual.view('u4'))
        # Replay the hardware convention independently with 64-bit integer multiplies.
        ref = rounded(x)
        for t in range(f.steps):
            h = ref
            for i,(start, scale, bias) in enumerate([(0,f.scales[t],f.time[t]),
                       (3,f.hidden_scale,f.second), (11,f.hidden_scale,f.last)]):
                shift = d[t,:,start:start+h.shape[1]].astype(np.int64)
                z = (h / scale).astype(float)
                norm = np.floor(L*z+.5)/L
                m = np.clip(np.floor(norm+.5+shift/(2*L)), -127,127).astype(np.int64)
                c = f.codes[i].astype(np.int64)
                sc = scale*f.weight_scales[i]
                corr = bias - (shift @ c).astype(F)*sc/F(2*L)
                h = (m @ c).astype(F)*sc + corr
                if i < 2:
                    h = np.tanh(h)
            ref = ref + h / F(f.steps)
        np.testing.assert_array_equal(ref.view('u4'), full.view('u4'))
        for order in [[i] for i in range(len(x))]+[self.rng.permutation(len(x))]:
            r = deployed(f, x[order], ranks[:, order])[0]
            np.testing.assert_array_equal(full[order].view('u4'), r.view('u4'))
            np.testing.assert_array_equal(f.smooth(x)[order], f.smooth(x[order]))
            for fmt in FORMATS:
                np.testing.assert_array_equal(report(full[order],fmt), report(r,fmt))

    def test_inversion(self):
        def forward(x):
            return self.proxy.run(x,'additive',self.caps,noise(self.ranks))
        y, ld, _ = forward(self.x)
        z, lz, residual, _ = back_shifted(self.proxy, np.vstack([y,y]), self.caps, self.ranks)
        self.assertLess(residual, 2.e-14)
        np.testing.assert_allclose(z,np.vstack([self.x,self.x]),atol=5.e-13,rtol=0.)
        np.testing.assert_allclose(lz,np.tile(ld,2),atol=5.e-13,rtol=0.)
        jac = [(forward(self.x+a)[0]-forward(self.x-a)[0])/2.e-5
               for a in 1.e-5*np.eye(3)]
        numeric = np.linalg.slogdet(np.stack(jac,1))[1]
        np.testing.assert_allclose(ld, numeric, atol=2.e-8, rtol=0.)


if __name__ == '__main__':
    unittest.main()

