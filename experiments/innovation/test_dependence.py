import unittest
import numpy as np
from scipy.spatial.distance import cdist
from experiments.innovation.dependence import (KNOTS,interpolate,width,norta_adj,markov,innovations,
                        response,target_adj,crps,scores,lag1,sample)
class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(411)
    def test_gaussian(self):
        x=self.rng.normal(size=(4,9,1)); s=self.rng.uniform(.25,3,(4,9,1))
        q=x+s*KNOTS
        z=self.rng.normal(size=(4,9,512))*3
        np.testing.assert_allclose(interpolate(q,z),x+s*z,atol=1e-12)
        np.testing.assert_allclose(width(q),s[...,0])
        r=self.rng.uniform(-.95,.99,(4,8))
        sd=s[...,0]
        d=np.c_[sd[:,0],np.sqrt(sd[:,1:]**2+sd[:,:-1]**2-2*r*sd[:,1:]*sd[:,:-1])]
        np.testing.assert_allclose(target_adj(q,d[...,None]*KNOTS),r,atol=1e-7)
        np.testing.assert_allclose(norta_adj(q,r),r,atol=1.e-6)
        a=markov(r)
        np.testing.assert_allclose(np.sum(a[:,:-1]*a[:,1:],axis=-1),r,atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(a,axis=-1),1)
    def test_impulse(self):
        psi=np.array([[1.,0.,.9,0.,-.5],[1.,.75,.75**2,.75**3,.75**4]])
        h=psi.shape[1]; a=innovations(psi)
        futures=self.rng.normal(size=(2,200000,h))
        raw=np.array([[np.convolve(z,b)[:h] for z in series] for series,b in zip(futures,psi)])
        empirical=np.stack([np.corrcoef(s.T) for s in raw])
        np.testing.assert_allclose(a@a.transpose(0,2,1),empirical,atol=.01)
        lo=np.zeros((2,h,len(KNOTS)))
        hi=lo.copy(); hi[:,:-1]=2*psi[:,1:,None]
        np.testing.assert_allclose(response(dict(lower=-np.ones(2),upper=np.ones(2),lo=lo,hi=hi)),psi)
    def test_degenerate(self):
        q=np.zeros((1,12,len(KNOTS)))
        np.testing.assert_allclose(norta_adj(q,target_adj(q,q)),0)
        np.testing.assert_allclose(lag1(np.ones((1,6))),0)
        np.testing.assert_allclose(interpolate(q,np.ones((1,12,5))),0)
    def test_proper_scores(self):
        y=self.rng.normal(size=(3,5))
        samples=self.rng.normal(size=(3,9,5))
        out=scores(samples,y)
        for i in range(len(y)):
            s=samples[i]
            exact=np.mean(np.linalg.norm(s-y[i],axis=1))-.5*cdist(s,s).mean()
            self.assertAlmostEqual(out['energy'][i]*np.sqrt(5),exact)
            z=s.sum(1)
            exact=np.abs(z-y[i].sum()).mean()-.5*np.abs(z[:,None]-z).mean()
            self.assertAlmostEqual(out['sum'][i],exact)
            v=np.sqrt(np.abs(s[:,:,None]-s[:,None,:])).mean(0)
            target=np.sqrt(np.abs(y[i,:,None]-y[i,None,:]))
            self.assertAlmostEqual(out['variogram'][i],np.sum((v-target)**2)/20)

if __name__=='__main__':unittest.main()
