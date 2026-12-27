"""Exact integer checks with independently enumerated finite ensembles."""
from itertools import product, combinations_with_replacement
import math
import unittest
import numpy as np
from experiments.episodes import quant as q


def brute(h,k,m):
    """Enumerate all multisets of m binary paths and group by supplied counts."""
    paths=np.array(list(product([0,1],repeat=h)),dtype=int)
    n=h-k+1
    hit=np.stack([paths[:,i:i+k].min(axis=1) for i in range(n)],axis=1)
    inp=np.concatenate([hit,hit[:,:-1]*hit[:,1:]],axis=1)
    outs=np.array([hit[:,i:j+1].max(axis=1) for i in range(n) for j in range(i,n)]).T
    # Paths with the same successful windows are interchangeable.
    inp,idx=np.unique(inp,axis=0,return_index=True)
    outs=outs[idx]
    idx=np.array(list(combinations_with_replacement(range(len(inp)),m)))
    table=inp[idx].sum(1)
    event=outs[idx].sum(1)
    unique,inverse=np.unique(table,axis=0,return_inverse=True)
    lower=np.full((len(unique),outs.shape[1]),m)
    upper=np.zeros_like(lower)
    np.minimum.at(lower,inverse,event)
    np.maximum.at(upper,inverse,event)
    return unique,lower,upper


class QuantTest(unittest.TestCase):
    def test_exact(self):
        cases=decisions=0
        for h in range(1,7):
            for k in range(1,h+1):
                for m in [1,2,3]:
                    x,l,u=brute(h,k,m)
                    self.assertTrue(q.check(x,k,m).all())
                    lo,hi=q.all_bounds(x,k,m)
                    np.testing.assert_array_equal(lo,l)
                    np.testing.assert_array_equal(hi,u)
                    cases+=len(x)
                    left,right,_=q.intervals(h-k+1,k)
                    for t in range(1,m+1):
                        c,_=q.frontiers(x,k,t)
                        decoded,hits=q.decode_bits(q.frontier_bits(c),k)
                        np.testing.assert_array_equal(decoded[:,right]>=left,u>=t)
                        np.testing.assert_array_equal(hits[:,right]>=left,l>=t)
                        decisions+=l.size
        print('Finite feasible tables',cases,'tri-state queries',decisions)

    def test_optimal(self):
        comparisons=0
        rng=np.random.default_rng(515)
        for h in range(1,7):
            for k in range(1,h+1):
                x,l,u=brute(h,k,3)
                for grid in [1,2]:
                    w,a,b=brute(h,k,grid)
                    s=rng.choice(len(x),min(20,len(x)),replace=False)
                    entries=abs(w[None,:,:]*3-grid*x[s,None,:]).max(-1)
                    sides=np.maximum(abs(a[None,:,:]*3-grid*l[s,None,:]).max(-1),
                                     abs(b[None,:,:]*3-grid*u[s,None,:]).max(-1))
                    def loss(name,e,p):
                        if name=='entries':return e
                        if name=='endpoints':return p
                        return np.maximum(e,p)
                    for method in ('entries','joint','endpoints'):
                        enc=q.release(x[s],k,3,grid,method)
                        self.assertTrue(q.check(enc,k,grid).all())
                        lb,ub=q.all_bounds(enc,k,grid)
                        ae=abs(enc*3-grid*x[s]).max(-1)
                        ap=np.maximum(abs(lb*3-grid*l[s]).max(-1),abs(ub*3-grid*u[s]).max(-1))
                        np.testing.assert_array_equal(loss(method,ae,ap),
                                                      loss(method,entries,sides).min(-1))
                        comparisons+=len(enc)
        print('Grid encoder vs exhaustive optimization',comparisons)

    def test_bounds_and_shifts(self):
        rng=np.random.default_rng(265)
        for n in [1,2,3,6,9,24]:
            for k in [1,2,4,10]:
                for m,r in [(3,2),(4,9),(20,7),(51,31),(128,15)]:
                    x=q.extract(rng.random((8,m,n+k-1))<.8,k)
                    l,u=q.all_bounds(x,k,m)
                    costs={}
                    for method in q.METHODS:
                        z=q.release(x,k,m,r,method)
                        self.assertTrue(q.check(z,k,r).all())
                        a,b=q.all_bounds(z,k,r)
                        e=abs(m*z-r*x).max(-1)
                        p=np.maximum(abs(m*a-r*l).max(-1),abs(m*b-r*u).max(-1))
                        costs[method]=np.maximum(e,p)
                        if method in ('gap','shift_search','joint'):
                            self.assertTrue((2*n*costs[method]<=(2*n-1)*m).all())
                        if method=='endpoints':
                            d=2 if n==1 else 3 if n==2 else 2*n-2
                            self.assertTrue((d*p<=(d-1)*m).all())
                    for method in ('half','gap','entries','shift_search','endpoints'):
                        self.assertTrue((costs['joint']<=costs[method]).all())
                    for method in ('half','gap'):
                        self.assertTrue((costs['shift_search']<=costs[method]).all())

    def test_tight(self):
        for n in range(1,41):
            for k in [1,3,5]:
                for r in [2,3,11]:
                    t=2*n
                    x=np.array([[t+1]*n+[t-1]*(n-1)])
                    enc=q.release(x,k,t*r,r,'joint')
                    l,u=q.all_bounds(x,k,t*r)
                    a,b=q.all_bounds(enc,k,r)
                    error=max(abs(t*enc-x).max(),abs(t*a-l).max(),abs(t*b-u).max())
                    self.assertEqual(error,t-1)
                    d=2 if n==1 else 3 if n==2 else 2*n-2
                    if n==1: x=np.array([[1]])
                    elif n==2: x=np.array([[1,1,0]])
                    else:
                        A=np.r_[2,d+2*np.arange(1,n)-1]
                        B=np.r_[2*np.arange(1,n-1),2*(n-2),A[-1]]
                        x=np.r_[A-np.r_[0,B[:-1]],A[:-1]-B[:-1]][None,:]
                    enc=q.release(x,k,d*r,r,'endpoints')
                    l,u=q.all_bounds(x,k,d*r)
                    a,b=q.all_bounds(enc,k,r)
                    self.assertEqual(max(abs(d*a-l).max(),abs(d*b-u).max()),d-1)

    def test_catalan(self):
        total=0
        for n in range(1,11):
            front=np.array([s for s in combinations_with_replacement(range(-1,n),n)
                             if all(x<=i for i,x in enumerate(s))])
            count=math.comb(2*n+2,n+1)//(n+2)
            self.assertEqual(len(front),count)
            # Integer construction with epsilon = 2/m and tau = 1/5.
            m=10*(n+1)
            a=m//5+2*front+1
            p=2*np.arange(n)
            x=np.c_[a-p,a[:,:-1]-p[1:]]
            self.assertTrue(q.check(x,4,m).all())
            c,h=q.frontiers(x,4,m//5)
            np.testing.assert_array_equal(c,front)
            z=q.frontier_bits(c)
            self.assertEqual(len(np.unique(z,axis=0)),count)
            decoded,hits=q.decode_bits(z,4)
            np.testing.assert_array_equal(decoded,front)
            np.testing.assert_array_equal(h,hits)
            self.assertEqual(q.optimal_bits(n),(count-1).bit_length())
            total+=count
        print('Distinct monotone tables',total)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            q.release(np.array([[0,1,1]]),3,3,7,'joint')
        with self.assertRaises(ValueError):
            q.decode_bits([0,1,1,1],1)
        with self.assertRaises(ValueError):
            q.frontier_bits(np.array([1,1]))


if __name__=='__main__':unittest.main()

