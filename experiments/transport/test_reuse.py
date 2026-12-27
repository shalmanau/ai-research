"""Independent variation checks for T5a gradient rows, phase and group statistics."""
import unittest
import numpy as np
from experiments.transport.reuse import (features,calibrated,score_rows,offsets,
                                         deployed,SCORES,WIDTHS)
from experiments.transport.model import NeuralMap
from experiments.transport.rank import FiniteSampler
from experiments.transport.test_model import random_params
from transport import Flow


def explicit_response(proxy,caps,y,shift):
    """Recover every perturbed state quantizer input directly at a fixed output."""
    current = y.copy()
    rows = []
    for t in reversed(range(proxy.steps)):
        z = current
        for _ in range(60):
            step = proxy.advance(z,t,'additive',caps[t],shift[t],jac=False)[0]
            prev = current-(step-z)
            if np.max(np.abs(prev-z))<2.e-15:
                z=prev
                break
            z=prev
        else:
            raise RuntimeError('explicit inverse')
        rows.append(z*proxy.levels/caps[t]+shift[t,:,:proxy.d])
        current = z
    return np.concatenate(rows[::-1],axis=1)


class TestReuse(unittest.TestCase):
    def setUp(self):
        self.w = random_params(seed=9132,d=2,w=4)
        self.rng = np.random.default_rng(515)
        self.proxy = NeuralMap(self.w,True,steps=4)
        self.caps = np.linspace(3.,4.,4)

    def test_derivatives(self):
        y = self.rng.normal(size=(5,2))
        u = np.zeros((4,len(y),self.proxy.dim))
        out,diag,sq = features(self.proxy,self.caps,y,True)
        ctrl = explicit_response(self.proxy,self.caps,y,u)
        np.testing.assert_allclose(out['equal'],np.exp(2.j*np.pi*ctrl),atol=5.e-12)
        response=[]
        for t in range(4):
            for j in range(self.proxy.dim):
                u[t,:,j] = 4.e-5
                hi = explicit_response(self.proxy,self.caps,y,u)
                lo = explicit_response(self.proxy,self.caps,y,-u)
                response.append((hi-lo)/8.e-5)
                u[t,:,j] = 0.
        matrix = np.stack(response,axis=-1)
        sites = [t*self.proxy.dim+i for t in range(4) for i in range(2)]
        exact = np.diagonal(matrix[:,:,sites],axis1=1,axis2=2)
        np.testing.assert_allclose(diag,exact,rtol=0.,atol=2.e-8)
        np.testing.assert_allclose(sq,(matrix*matrix).sum(-1),rtol=0.,atol=2.e-8)

    def test_shifts(self):
        f = FiniteSampler(Flow(self.w,4), self.caps)
        x = self.rng.normal(size=(20,2))
        for group in (1,5):
            d = offsets(self.rng,4,len(x),self.proxy.dim,group)
            self.assertTrue(np.all(d%2==1))
            same = (d[:,1:,:]==d[:,:-1,:]).all((0,2))
            np.testing.assert_array_equal(same, np.arange(1,20)%group!=0)
            full = deployed(f,x,offsets=d)[0]
            for i in range(len(x)):
                alone = deployed(f,x[i:i+1],offsets=d[:,i:i+1])[0]
                np.testing.assert_array_equal(full[i:i+1].view('u4'),alone.view('u4'))

    def test_group_inner_products(self):
        y = self.rng.normal(size=(20,2))
        cal = self.rng.normal(size=(12,2))
        feat = features(self.proxy,self.caps,y)
        bank = calibrated(self.proxy,self.caps,cal)
        sizes = (3,5)
        score = score_rows(feat,bank,group=5,sizes=sizes)
        self.assertEqual(score.shape,(4,2,len(SCORES)))
        for j,k in enumerate(SCORES):
            if k in feat:
                ctr = feat[k]-bank[0][k]
                gram = (ctr @ ctr.conj().T).real
            else:
                w = WIDTHS[j-5]
                pool = np.concatenate([y,cal])
                d = np.square(pool[:,None]-pool).sum(-1)
                mat = np.exp(-.5*d/(w*w*y.shape[1]))
                delta = np.column_stack([np.eye(len(y)),-np.ones((len(y),len(cal)))/len(cal)])
                gram = delta @ mat @ delta.T
            for g in range(4):
                for b,n in enumerate(sizes):
                    val = np.mean([gram[5*g+a,5*g+c] for a in range(n)
                                   for c in range(n) if a!=c])
                    self.assertAlmostEqual(val,score[g,b,j],places=11)


if __name__ == '__main__':
    unittest.main()

