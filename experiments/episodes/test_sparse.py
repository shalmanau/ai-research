import unittest
import numpy as np
from .runs import repair
from .sparse import sharp_capped,elementary
from .bounds import sharp_full
from .test_runs import universe,exact_lp

class TestCapped(unittest.TestCase):
    def test_all_orders(self):
        rng=np.random.default_rng(550)
        for h in range(2,9):
            x,F=universe(h)
            for tag in ['dense','sparse','incoherent']:
                p=rng.random(len(x))
                if tag=='sparse':p[p<.7]=0;p[-1]=1.
                p/=p.sum()
                q=np.einsum('n,nbij->bij',p,F)[None]
                if tag=='incoherent':
                    rnd=np.triu(rng.random(q.shape),k=1)
                    d=np.arange(h);rnd[:,:,d,d]=q[:,:,d,d]
                    q=repair(rnd)
                for k in range(1,h+1):
                    last=np.array([0.,1.])
                    for K in range(max(k,2),h+1):
                        b=sharp_capped(q,K,k)[0]
                        truth=exact_lp(F,q[0],k,K)
                        np.testing.assert_allclose(b,truth,atol=1.e-8)
                        self.assertTrue(b[0]>=last[0]-1.e-8 and b[1]<=last[1]+1.e-8)
                        last=b
                    np.testing.assert_allclose(last,sharp_full(q,k)[0],atol=1.e-9)
                    z=elementary(q,k)[0]
                    self.assertTrue(last[0]>=z[0]-1e-8 and last[1]<=z[1]+1e-8)
if __name__=='__main__':unittest.main()
