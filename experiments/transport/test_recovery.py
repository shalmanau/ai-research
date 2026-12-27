"""Invariant tests for T8 reachability replay, integer masses and estimators."""
import unittest
import numpy as np
from experiments.transport.recovery import (
    bounds,thresholds,draw,rank_interval,dither_trial,smooth_trial,stochastic_trial,L,
    F,I,report,gaussian)
from experiments.transport.rank import FiniteSampler, NeuralMap
from experiments.transport.test_model import random_params
from transport import Flow


class TestRecovery(unittest.TestCase):
    def test_bins(self):
        for fmt in ('binary16','fixed20'):
            c=report(np.array([[0.,-0.,.99,1.,2.,.0007,-5.7],[65504.]*7], F),fmt)
            lo,hi,ok=bounds(c,fmt)
            np.testing.assert_array_equal(ok,[True,False])
            for t in (.15,.45,.85):
                a=t*lo[0]+(1-t)*hi[0]
                np.testing.assert_array_equal(report(a.astype(F),fmt),c[0])

    def test_ranks(self):
        # Exhaustively check saturated CDF masses, including ties and impossible codes.
        u=np.array([-350,-128.25,-127.6,-127.5,-127.,-126.5001,-1.5,-.4,-.01,-.0,.04,
                    .5,1.000132,1.4,1.999999,126.01,126.9,127.,127.8,128.,360],dtype=F)
        idx = np.arange(L,dtype=np.uint16)
        for order in (2,3):
            info = thresholds(u,F(1.),order)
            all_codes = draw(tuple(a[:,None] for a in info),idx)
            self.assertTrue((np.diff(all_codes,axis=1)>=0).all())
            tab = np.stack([np.bincount(k+127,minlength=255) for k in all_codes])
            for j in range(255):
                lo,hi = rank_interval(info,j-127)
                np.testing.assert_array_equal(hi-lo,tab[:,j])
            for x,row in zip(u.astype(float),tab):
                y = np.arange(-127,128,dtype=float)
                if abs(x)>125:continue
                dist = abs(x-y)
                if order==2:
                    expected = np.maximum(0.,1-dist)
                else:
                    expected = np.where(dist<.5,.75-dist**2,
                                        .5*np.maximum(0.,1.5-dist)**2)
                np.testing.assert_allclose(row/L,expected,rtol=0.,atol=1./L)

    def test_synthetic_paths(self):
        rng=np.random.default_rng(5687)
        w=random_params(884,d=3,w=8)
        f=Flow(w,steps=4)
        caps=np.array([3.,3.25,3.8,3.75])
        ft=FiniteSampler(f,caps)
        q=NeuralMap(w,True,steps=4)
        t=NeuralMap(w,False,steps=4)
        for fmt in ('fixed20','binary16'):
            c=report(rng.normal(size=(64,3)).astype(F),fmt)
            lo,hi,_=bounds(c,fmt)
            y=lo+rng.random(c.shape)*(hi-lo)
            z,j=t.back(c.astype(float))
            logq=gaussian(z)-j
            for fn,extra in [(dither_trial,()),(smooth_trial,()),
                             (stochastic_trial,(2,)),(stochastic_trial,(3,))]:
                ok,amb,v=fn(ft,q,caps,y,c,fmt,logq,rng,*extra)
                self.assertGreater(ok.sum(),0)
                self.assertTrue(np.isfinite(v[ok]).all())
                self.assertEqual(ok.shape,amb.shape)

    def test_reverse_lower(self):
        # Exhaustive finite example. Report the integer y itself and let the
        # input be a discrete uniform over a larger range. The zero proposal
        # events are omitted and never produce upward bias.
        for order in (2,3):
            xs=np.arange(-8,9,dtype=F)
            scale=F(3.2)
            pi=thresholds(xs,scale,order)
            total={}
            for x in xs:
                counts=draw(thresholds(x,scale,order),np.arange(L))
                for code,k in zip(*np.unique(counts,return_counts=True)):
                    y=int(x)+int(code)*2
                    total[y]=total.get(y,0)+int(k)
            checked=0
            for y,mass in total.items():
                target=np.arange(-8,9,dtype=I)
                query=thresholds(F(y/1.625),scale,order)
                lo,hi=rank_interval(query,target)
                z=y-2*target
                a,b=rank_interval(thresholds(z.astype(F),scale,order),target)
                accepted=(np.abs(z)<=8)&(hi>lo)
                self.assertLessEqual(int((b-a)[accepted].sum()),mass)
                checked+=1
            self.assertGreater(checked,8)


if __name__ == '__main__':
    unittest.main()

