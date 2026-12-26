"""Small algebraic and bit packing tests for the communication protocol."""
import numpy as np
from scipy.sparse import csr_matrix
from compression import *
def run():
 rng=np.random.default_rng(9456)
 for bits in (1,2,4,8):
  ids=rng.integers(0,2**bits,(9,384),dtype='u1')
  buff=pack(ids,bits)
  assert len(buff)==9*384*bits//8
  assert np.array_equal(unpack(buff,9,384,bits),ids)
  ref=bytes(sum(int(value)<<(j*bits) for j,value in enumerate(chunk)) for chunk in ids.reshape(-1,8//bits))
  assert buff==ref
 raw=rng.normal(size=(410,384))
 b=rng.normal(size=(14,len(raw)))
 x,y=factors(raw)
 h=b@x@np.linalg.solve(x.T@x+len(x)/384*np.eye(384),x.T)
 assert np.max(abs(h-b@y@y.T))<1.e-10
 a=rng.uniform(size=(len(raw),66))**10
 a[:,0]=0.;a[:,1]=1.
 w,c=lexical_basis(csr_matrix(a),y)
 norm=a-a.mean(0)
 norm/=np.maximum(1.e-12,np.linalg.norm(norm,axis=0))
 assert np.max(abs(c-y.T@norm@norm.T@y))<1.e-9
 for k in (3,17,54):
  mat=w[:,:k]
  exact_loss,upper=discarded(mat,c,y)
  assert upper<=discarded(np.eye(384)[:,:k],c,y)[1]+1.e-8
  f=y@mat
  expected=np.square((y@y.T-f@f.T)@norm).sum()
  assert abs(expected-exact_loss)<1.e-8
 for label,code in codes(x,y,w):
  got=code.read()
  assert np.isfinite(got).all()
  assert np.linalg.norm(got)>0.
  assert got.shape[0]==len(x)
  if label.endswith('_4'):assert len(code.payload)==len(x)*64+256
  if label.startswith('pq_'):assert len(code.payload)==len(x)*64+12288
  if label.endswith('_32'):assert len(code.payload)==len(x)*512
  assert np.max(abs(score_code(code,b)-b@got@got.T))<1.e-8
 print('passed bit, factor, and residual bounds')
if __name__=='__main__':run()
