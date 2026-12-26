"""Small self-contained factor codes for a retired encoder.

No query vector or relevance judgment enters the fit. Packed payloads use
little-endian FP16 tables. Dimensions and codec are specified by protocol.
"""
from dataclasses import dataclass
import numpy as np
from bridge import rms
from scipy.linalg import eigh
def orient(x):
 # The matrix product is invariant to sign, but the code payload should be stable.
 s=np.sign(x[np.argmax(abs(x),axis=0),np.arange(x.shape[1])])
 return x*np.where(s==0,1.,s)[None,:]
def factors(x):
 x=rms(x.astype('d'))
 n,d=x.shape
 w,v=eigh(x.T@x,driver='evd')
 eig=np.maximum(w[::-1],0.)
 y=x@orient(v[:,::-1])
 y/=np.sqrt(eig+n/d)[None,:]
 assert np.max(abs(y.mean(0)))<1.e-9
 return x,y

def lexical_basis(bm,y):
 # bm is the matrix of corpus-only term payloads, with documents as rows.
 n,d=y.shape
 a=bm.astype('d')
 total=np.asarray(a.sum(0)).ravel()
 var=np.asarray(a.multiply(a).sum(0)).ravel()-total*total/n
 inv=np.divide(1.,np.sqrt(np.maximum(var,0.)),where=var>1.e-14,out=np.zeros_like(var))
 # Center y explicitly so a.T @ centered(y) equals centered(a).T @ y.
 coeff=a.T@(y-y.mean(0))
 coeff*=inv[:,None]
 c=coeff.T@coeff
 vals,w=eigh(c,driver='evd')
 return orient(w[:,::-1]),c

def discarded(w,c,y):
 s=np.eye(len(c))-w@w.T
 discarded=s@c@s
 exact=np.trace((y.T@y)@discarded)
 bound=np.trace(discarded)
 assert -1.e-8<=exact<=bound+1.e-8
 return float(exact),float(bound)

def rotation(d,seed):
 q,r=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,d)))
 return orient(q)

def pack(ids,bits):
 assert bits in (1,2,4,8)
 n,k=ids.shape
 group=8//bits
 assert k%group==0 and ids.min()>=0 and ids.max()<2**bits
 shift=np.arange(group,dtype=np.uint8)*bits
 x=ids.astype('u1').reshape(n,k//group,group)
 return np.bitwise_or.reduce(x<<shift,axis=2).tobytes()

def unpack(payload,n,k,bits):
 group=8//bits
 assert len(payload)==n*k//group
 shift=np.arange(group,dtype=np.uint8)*bits
 raw=np.frombuffer(payload,dtype='u1').reshape(n,k//group,1)
 return ((raw>>shift)&(2**bits-1)).reshape(n,k)

@dataclass(frozen=True)
class Code:
 n:int
 k:int
 bits:int
 mode:str
 payload:bytes
 def read(self):
  if self.mode=='fp32':
   return np.frombuffer(self.payload,dtype='<f4').reshape(self.n,self.k).astype('d')
  size=self.n*self.k*self.bits//8
  idx=unpack(self.payload[:size],self.n,self.k,self.bits)
  table=np.frombuffer(self.payload[size:],dtype='<f2').astype('d')
  if self.mode=='pq':
   assert table.size==self.k*16*3
   return table.reshape(self.k,16,3)[np.arange(self.k)[None,:],idx].reshape(self.n,self.k*3)
  assert self.mode=='scalar' and table.shape==(self.k,)
  if self.bits==1:levels=2.*idx-1.
  elif self.bits==2:levels=np.array([ -1.5104,-.4528,.4528,1.5104 ])[idx]
  else:
   v=2**(self.bits-1)-1
   assert int(idx.max())<=2*v
   levels=idx.astype('d')-v
  return levels*table

def exact(y):
 return Code(len(y),y.shape[1],32,'fp32',y.astype('<f4').tobytes())
def scalar(y,bits):
 n,k=y.shape
 if bits==1:
  scale=np.mean(abs(y),axis=0)
 elif bits==2:
  scale=y.std(0)
 elif bits in (4,8):
  vmax=2**(bits-1)-1
  scale=3*y.std(0)/vmax
 else:raise ValueError(bits)
 fp16=np.maximum(scale,2.**-23).astype('<f2')
 z=y/fp16.astype('d')
 if bits==1:ids=(z>=0).astype('u1')
 elif bits==2:ids=np.searchsorted(np.array([-.9816,0.,.9816]),z).astype('u1')
 else:ids=(np.clip(np.rint(z),-vmax,vmax)+vmax).astype('u1')
 code=Code(n,k,bits,'scalar',pack(ids,bits)+fp16.tobytes())
 assert np.array_equal(unpack(code.payload[:n*k*bits//8],n,k,bits),ids)
 return code

def product(y,seed=672023):
 rng=np.random.default_rng(seed)
 n,d=y.shape
 assert d==384
 books=np.empty((128,16,3),dtype='<f2')
 ids=np.empty((n,128),dtype='u1')
 def nearest(rows,centers):
  return np.argmin((centers*centers).sum(1)[None,:]-2*rows@centers.T,axis=1)
 for j in range(128):
  vals=np.ascontiguousarray(y[:,3*j:3*j+3])
  centroids=vals[rng.choice(n,16,replace=False)].copy()
  for _ in range(12):
   ix=nearest(vals,centroids)
   hist=np.bincount(ix,minlength=16)
   for k in range(3):
    np.divide(np.bincount(ix,weights=vals[:,k],minlength=16),hist,
              out=centroids[:,k],where=hist>0)
  books[j]=centroids
  ids[:,j]=nearest(vals,books[j].astype('d'))
 return Code(n,128,4,'pq',pack(ids,4)+books.tobytes())

def codes(x,y,w):
 # Each yielded state can be decoded without the original axes or vocabulary.
 spec=np.eye(y.shape[1])
 for name,basis in [('principal',spec),('lexical',w)]:
  for k,bits in ((128,4),(64,8),(256,2),(128,32)):
   f=y@basis[:,:k]
   yield name+'_'+str(bits),exact(f) if bits==32 else scalar(f,bits)
 for i,seed in enumerate((672021,672022)):
  f=y@rotation(y.shape[1],seed)
  yield 'random4_'+str(i),scalar(f[:,:128],4)
  yield 'binary_'+str(i),scalar(f,1)
 yield 'pq_factor',product(y)
 yield 'pq_raw',product(x)

def score_code(code,b):
 """For a scalar factor use only decoded rows and the lexical query score."""
 y=code.read()
 return (b@y)@y.T
