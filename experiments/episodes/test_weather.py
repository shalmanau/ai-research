"""Falsification tests for the weather kernels. Compile weather_flow.cc first."""
import itertools, unittest

import numpy as np
from .weather_solver import counts,run_flow,PairLP
from .test_runs import universe
from .test_minimal import lp
from .bounds import sharp_full,sharp_adjacent
from .sparse import sharp_capped
from .minimal import minimal_bounds


class TestForecastPanel(unittest.TestCase):
    def test_exact_against_direct_paths(self):
        rng=np.random.default_rng(108)
        for h in range(2,10):
            x,F=universe(h)
            for k in range(2,h+1):
                for m in [3,20]:
                    z=x[rng.integers(len(x),size=(2,m))]
                    q=counts(z)
                    s=run_flow(q,m,k)
                    for case in range(len(q)):
                        mask=np.zeros_like(q[case],dtype=bool)
                        for d in [k-1,k]:
                            loc=np.arange(h-d)
                            mask[1,loc,loc+d]=True
                        ab=lp(F,q[case]/m,k,mask)
                        np.testing.assert_allclose(ab,[s['packing'][case],min(1,s['expected'][case])],atol=1.e-8)
                        fullmask=np.triu(np.ones_like(mask))
                        full=lp(F,q[case]/m,k,fullmask)
                        np.testing.assert_allclose(full,[s['lo'][case],s['hi'][case]],atol=1.e-8)
                    pair=PairLP(h,k).apply(q,m)
                    np.testing.assert_allclose(pair,sharp_adjacent(q/m,k),atol=1.e-8)

    def test_pruning_and_integers(self):
        rng=np.random.default_rng(812)
        for h in (2,3,7,9,16,20,37):
            for m in [1,2,7,51]:
                z=rng.integers(2,size=(24,m,h))
                # Inject deterministic interiors, repeated equal members and deterministic ends.
                z[:10,:,:h//3]=0;z[:16,:,h//2::3]=1
                z[5:10,:,h//3:]=0
                z[12:16,:,1:-1]=z[12:16,:1,1:-1]
                q=counts(z)
                for k in sorted({2,min(3,h),min(4,h),h//2+1,h}):
                    s=run_flow(q,m,k)
                    pair=np.stack([s['lo'],s['hi']],axis=1)
                    np.testing.assert_allclose(pair,minimal_bounds(q/m,k),atol=1.e-9)
                    if m==7 and h<=20:
                        np.testing.assert_allclose(pair,sharp_full(q/m,k),atol=1.e-9)
                        for lab,cap in [('cap',k),('cap1',min(k+1,h))]:
                            p=sharp_capped(q/m,cap,k)
                            np.testing.assert_allclose(p,np.c_[s[lab+'_lo'],s[lab+'_hi']],atol=1.e-9)
                    self.assertTrue(np.all(s['fixed']>=s['active']))
                    self.assertTrue(np.all(s['active_trim']<=s['fixed_trim']))
                    self.assertTrue(np.all(s['action']<=s['active_trim']))
                    self.assertTrue(np.all(s['window']<=s['packing']+1e-10))

    def test_all_two_atom_laws(self):
        for h in range(2,8):
            x=np.array(list(itertools.product([0,1],repeat=h)),int)
            z=x[np.array(list(itertools.combinations_with_replacement(range(len(x)),2)))]
            q=counts(z)
            for k in range(2,h+1):
                s=run_flow(q,2,k)
                event=np.lib.stride_tricks.sliding_window_view(z,k,axis=2).all(-1).any(-1).mean(-1)
                self.assertTrue(np.all((s['lo']<=event)&(event<=s['hi'])))


if __name__=='__main__':unittest.main()

