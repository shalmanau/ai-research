"""Canonicalize a 3D bottom eigenspace using a constant and a fourth moment.

Only correlations and known hyperparameters enter the estimator. This is
designed for permutations of one feature space. A general rotation of the
feature space does not preserve the all-ones vector or the fourth moment.
"""
import numpy as np
import covariance as c
from repair_order import validate,inspect

def orient(U):
 """U contains orthonormal columns spanning a weak subspace of rank >= 2."""
 a=U.sum(0)
 n=np.linalg.norm(a)
 if n<1.e-10:raise ValueError('Constant vector has negligible weak projection')
 basis=U@np.linalg.qr((a/n)[:,None],mode='complete')[0]
 if basis[:,0].sum()<0:basis[:,0]*=-1
 X=basis[:,1:]
 M=(X.T*(X**2).sum(1))@X
 e,V=np.linalg.eigh((M+M.T)/2)
 basis[:,1:]=X@V
 return basis,e

def relative_features(U):
 z=abs(U[:,1:].T/abs(U[:,0]).clip(min=1.e-6)[None,:])
 return np.stack([((x-x.mean())/x.std().clip(min=1.e-8)).clip(-4,4).astype('f') for x in z])

def descriptor(K):
 e,V=np.linalg.eigh(K.astype('d'))
 oriented,m=orient(V[:,:3])
 return relative_features(oriented),float(e[3]-e[2]),float(m[1]-m[0])

def align(source,target):
 """Return target column indices in source order. The diagnostic is heuristic."""
 K=validate(source);H=validate(target)
 if K.shape!=H.shape:raise ValueError('Both correlation matrices must have the same size')
 x,left,ml=descriptor(K);y,right,mr=descriptor(H)
 a=list(c.channels(K));b=list(c.channels(H))
 A=[c.standardize(g) for g in a];B=[c.standardize(g) for g in b]
 v=c.seeds([a[1]],[b[1]])[0]
 penalty=-8*np.sum((x[:,:,None]-y[:,None,:])**2,axis=0)
 P=c.sink(v+penalty)
 for i in range(20):
  score=c.normscore(A[1]@P@B[1].T)
  P=c.sink((score+.42*v)*min(4,2+i*.5)+penalty)
 order=c.mapping(P)
 return dict(order=order,mode='moment3',source_gap=left,target_gap=right,
             source_moment_gap=ml,target_moment_gap=mr,**inspect(A,B,order))
