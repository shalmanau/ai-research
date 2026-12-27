"""Audit numerical and mathematical ingredients. No use of pilot outputs."""
import unittest
import numpy as np
from experiments.transport.model import (NeuralMap, channel, coupled, quantize,
                                         hinge, additive_loss)


def random_params(seed=411,d=3,w=8):
    rng=np.random.default_rng(seed)
    shapes=dict(a=(d,w),b=(w,w),c=(w,d),time=(9,w),b1=(w,),b2=(w,),b3=(d,))
    return {k:rng.normal(size=shape)*.2 for k,shape in shapes.items()}


def centered_jacobian(model,x,eps=None):
    def f(z):
        return model.run(z,'real' if eps is None else 'additive',noise=eps,jac=False)[0]
    h=1e-5
    return np.stack([(f(x+h*v)-f(x-h*v))/(2*h) for v in np.eye(model.d)],axis=1)


class TransportTests(unittest.TestCase):
    def test_jacobians(self):
        for quant in [False,True]:
            model=NeuralMap(random_params(),quant_weights=quant)
            rng=np.random.default_rng(411)
            x=rng.normal(size=(8,model.d))
            for eps in [None,rng.random((model.steps,len(x),model.dim))-.5]:
                y,logj,_=model.run(x,'real' if eps is None else 'additive',noise=eps)
                numerical=centered_jacobian(model,x,eps)
                np.testing.assert_allclose(np.linalg.slogdet(numerical)[1],logj,atol=2e-8)
                if eps is None:
                    back,j=model.back(y)
                    np.testing.assert_allclose(back,x,atol=1.e-12)
                    np.testing.assert_allclose(j,logj,atol=1.e-12)
                    np.testing.assert_allclose(additive_loss(x,logj,back,j),0.,atol=1e-11)

    def test_integer_dot(self):
        rng=np.random.default_rng(420)
        cap=1.73
        x=rng.normal(size=(1034,11))
        w=rng.normal(size=(11,64))
        xs=cap/127
        ws=abs(w).max(0)/127
        wi=np.clip(np.rint(w/ws),-127,127).astype(np.int32)
        xi=np.clip(np.rint(x/xs),-127,127).astype(np.int32)
        np.testing.assert_allclose(quantize(x,cap)@channel(w),(xi@wi)*xs*ws,atol=3e-14)
        # One offset per coordinate, shared across a batch. Precompute its bias term.
        shift=(rng.random(11)-.5)*xs
        xi=np.clip(np.rint((x+shift)/xs),-127,127).astype(np.int32)
        left=(xi@wi)*xs*ws-shift@channel(w)
        right=(quantize(x+shift,cap)-shift)@channel(w)
        np.testing.assert_allclose(left,right,atol=5.e-14)

    def test_dither_coupling(self):
        # A uniform additive error induces a uniform *subtractive dither shift*
        # even for locations outside the clipping range. Use exact arithmetic
        # on a fine dyadic grid away from half-bin ties.
        x=(np.arange(-30,31)/8)[:,None]
        e=(np.arange(4096)+.5)[None,:]/4096-.5
        delta=.25
        d=np.rint(x/delta+e)-x/delta-e
        np.testing.assert_array_equal(np.sort(d,axis=1),np.broadcast_to(e,d.shape))
        y,bad=coupled(x,delta,e,8,True)
        y0,bad0=coupled(x,delta,e,8,False)
        naive=delta*(np.clip(np.rint(x/delta+d),-8,8)-d)
        np.testing.assert_array_equal(bad,bad0)
        np.testing.assert_array_equal(y,naive)
        np.testing.assert_array_equal(y0[~bad],naive[~bad])
        self.assertTrue(bad.any() and (~bad).any())

    def test_lattice_bound(self):
        rng=np.random.default_rng(315)
        a=rng.uniform(size=(2000,1))
        v=rng.exponential(scale=.5,size=(2000,8))
        compare=rng.uniform(0,8,size=(2000,1))
        bound=(v*hinge(v,a)).sum(1,keepdims=True)-compare*hinge(compare,a)
        truth=np.maximum(0,v.sum(1,keepdims=True)-compare)
        self.assertTrue((bound<=truth+1e-12).all())
        k=np.arange(128)
        reference=np.max(a[...,None]*k-np.maximum(0,k-v[...,None]),axis=-1)
        np.testing.assert_allclose(reference,v*hinge(v,a),atol=1.e-14)

    def test_uniform_branches(self):
        # A smooth teacher scales [0,1] to [0,den/num]. Use a fine grid with
        # num input and den output cells in each equally weighted macro cell.
        for branches in [1,2,3,7,16]:
            for num,den in [(1,4),(2,3),(3,2),(4,3),(7,3),(6,2)]:
                multiplicity=np.bincount(np.arange(branches*num)%den,minlength=den)
                z=branches*num/den
                t=z%1
                tv=.5*np.mean(abs(multiplicity/z-1))
                self.assertAlmostEqual(tv,t*(1-t)/z,places=14)
                for level in [.05,.88,1.,1.45,3.]:
                    rhs=(1-t)*max(0,np.floor(z)/z-level)+t*max(0,(np.floor(z)+1)/z-level)
                    self.assertAlmostEqual(np.maximum(0,multiplicity/z-level).mean(),rhs,places=14)


if __name__=='__main__':unittest.main()

