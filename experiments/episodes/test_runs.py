"""Brute-force tests over binary strings, independent of flow representation."""
import unittest,itertools
import numpy as np
from scipy.optimize import linprog
from .runs import repair,event_curves,observed_events,law,inverse_quantile
from .bounds import sharp_full,sharp_adjacent

def universe(h):
    x=np.array(list(itertools.product([0,1],repeat=h)),dtype=int)
    flags=np.zeros((len(x),2,h,h))
    for b in (0,1):
        for i in range(h):
            for j in range(i,h):
                flags[:,b,i,j]=(x[:,i:j+1]==b).all(1)
    return x,flags

def exact_lp(flags,q,k,max_len):
    h=q.shape[-1]
    sel=(np.arange(h)[None]-np.arange(h)[:,None])
    sel=(sel>=0)&(sel<max_len)
    a=flags[:,:,sel].reshape(len(flags),-1)
    b=q[:,sel].ravel()
    event=np.diagonal(flags[:,1],offset=k-1,axis1=-2,axis2=-1).max(1)
    out=[]
    for sign in [1,-1]:
        res=linprog(sign*event,A_eq=a.T,b_eq=b,bounds=(0,None),method='highs')
        assert res.success
        out.append(sign*res.fun)
    return out

def mass(paths,p0,tr):
    vals=[]
    for path in paths:
        prob=p0[path[0]]
        start=0
        for t in range(1,len(path)+1):
            if t==len(path) or path[t]!=path[t-1]:
                prob*=tr[path[t-1],start,t-1]
                start=t
        vals.append(prob)
    return np.array(vals)

class Tests(unittest.TestCase):
    def test_bounds_and_paths(self):
        rng=np.random.default_rng(108)
        for h in range(2,9):
            x,F=universe(h)
            for tag in ['dense','sparse','point','bad']:
                p=rng.random(len(x))
                if tag=='sparse':p[rng.random(len(x))<.8]=0;p[0]=1
                if tag=='point':p[:]=0;p[len(x)//3]=1
                p/=p.sum()
                q=np.einsum('n,nbij->bij',p,F)[None]
                if tag=='bad':
                    raw=rng.random(q.shape)*np.triu(np.ones((h,h)),k=1)
                    d=np.arange(h);raw[:,:,d,d]=q[:,:,d,d]
                    q=repair(raw)
                else:np.testing.assert_allclose(q,repair(q),atol=1.e-12)
                for memory in range(2,h+1):
                    qc=repair(q,memory)
                    p0,tr=law(qc)
                    pr=mass(x,p0[0],tr[0])
                    self.assertAlmostEqual(pr.sum(),1.)
                    np.testing.assert_allclose(np.einsum('n,nbij->bij',pr,F),qc[0],atol=1.e-11)
                    # Verify entropy optimum by the Gibbs variational identity for each closure.
                    if tag!='bad' and np.all(pr[p>1.e-13]>1.e-25):
                        use=pr>1.e-25
                        self.assertAlmostEqual(np.dot((pr-p)[use],np.log(pr[use])),0.,places=8)
                    obs=observed_events(x.astype(bool))
                    pred=event_curves(qc)[0]
                    np.testing.assert_allclose(np.einsum('n,nij->ij',pr,obs),pred,atol=1.e-11)
                for k in range(1,h+1):
                    actual=sharp_full(q,k)[0]
                    expected=exact_lp(F,q[0],k,h)
                    np.testing.assert_allclose(actual,expected,atol=1.e-8)
                    if k>=2:
                        adj=sharp_adjacent(q,k)[0]
                        adjexp=exact_lp(F,q[0],k,2)
                        np.testing.assert_allclose(adj,adjexp,atol=1.e-8)
                        self.assertLessEqual(adj[0],actual[0]+1e-8)
                        self.assertGreaterEqual(adj[1],actual[1]-1e-8)
    def test_atoms(self):
        v=np.array([[[0.,0.,1.,1.,2.,2.]]])
        u=np.array([[-1.,0.,.5,1.,2.,3.]])
        got=inverse_quantile(v,np.array([.01,.1,.3,.7,.9,.99]),u)
        np.testing.assert_allclose(got[0,:,0],[0.,.1,.2,.7,1.,1.])
    def test_witness(self):
        # Same maximal-run frequencies, different correlations between disjoint runs.
        rows=np.array([[1,1,0,1,1],[0,1,0,1,0],[1,1,0,1,0],[0,1,0,1,1]])
        x,F=universe(5)
        ids=[np.flatnonzero((x==z).all(axis=1))[0] for z in rows]
        q=F[ids[:2]].mean(0)
        np.testing.assert_array_equal(q,F[ids[2:]].mean(0))
        np.testing.assert_allclose(sharp_full(q[None],2),[[.5,1.]])
if __name__=='__main__':unittest.main()
