"""Portable fixed-shape codecs for square feature correlations. NumPy only."""
import numpy as np
FORMATS=('f32','f16','f16_psd','chol16','root16','raw8','mu8','chol8','chol_mu8','root8','root_mu8','eig2_i8','eig3_i8','eig3_f16')
RIDGE=1.e-6
MU=31.
def cost(mode,n=384):
 if mode not in FORMATS:raise ValueError('Unknown format')
 if mode=='f32':return 2*n*(n+1)
 if mode in ('f16','f16_psd','chol16','root16'):return n*(n+1)
 raw=n*(n-1)//2+2
 if mode in ('raw8','mu8'):return raw
 if mode.startswith('eig'):
  k=int(mode[3])
  return raw+2*k+k*(n+2 if mode.endswith('i8') else 2*n)
 return raw+2*n
def unitdiag(A):
 q=np.sqrt(np.diag(A).clip(min=1.e-16))
 return A/q[:,None]/q[None,:]
def transform(K,name):
 Z=K.astype('d').copy()
 Z[np.diag_indices(len(Z))]+=RIDGE
 if name.startswith('chol'):return np.linalg.cholesky(Z)
 v,Q=np.linalg.eigh(Z)
 if v.min()<=0:raise ValueError('Regularized matrix not positive definite')
 return (Q*np.sqrt(v))@Q.T
def encode8(x,mu=False):
 scale=np.array([max(float(abs(x).max()),6.e-8)],dtype='<f2')
 z=(x.astype('d')/float(scale[0])).clip(-1,1)
 if mu:z=np.sign(z)*np.log1p(MU*abs(z))/np.log1p(MU)
 return scale.tobytes()+np.rint(z*127).astype('i1').tobytes()
def encode(K,mode):
 if mode not in FORMATS:raise ValueError('Unknown format')
 K=np.asarray(K)
 if K.ndim!=2 or len(K)!=K.shape[1] or not np.isfinite(K).all() or not np.allclose(K,K.T,atol=2.e-5):raise ValueError('Expected a finite symmetric matrix')
 n=len(K)
 if mode in ('f32','f16','f16_psd'):
  wire=K[np.tril_indices(n)].astype('<f4' if mode=='f32' else '<f2').tobytes()
 elif mode in ('chol16','root16'):
  wire=transform(K,mode)[np.tril_indices(n)].astype('<f2').tobytes()
 else:
  is_factor=mode.startswith(('chol','root'))
  M=transform(K,mode) if is_factor else K
  wire=encode8(M[np.tril_indices(n,-1)],'mu' in mode or mode.startswith('eig'))
  if is_factor:wire+=M.diagonal().astype('<f2').tobytes()
  if mode.startswith('eig'):
   values,U=np.linalg.eigh(K.astype('d'))
   k=int(mode[3])
   wire+=values[:k].astype('<f2').tobytes()
   for q in U[:,:k].T:wire+=encode8(q) if mode.endswith('i8') else q.astype('<f2').tobytes()
 assert len(wire)==cost(mode,n)
 return wire
def decode(wire,mode,n=384):
 if len(wire)!=cost(mode,n):raise ValueError('Payload length and codec do not agree')
 pos=0
 def take(dtype,size):
  nonlocal pos
  y=np.frombuffer(wire,dtype=dtype,count=size,offset=pos)
  pos+=y.nbytes
  return y.astype('d')
 def read8(k,mu=False):
  scale=take('<f2',1)[0]
  r=take('i1',k)/127.
  if mu:r=np.sign(r)*np.expm1(abs(r)*np.log1p(MU))/MU
  return r*scale
 full=mode in ('f32','f16','f16_psd','chol16','root16')
 i,j=np.tril_indices(n,0 if full else -1)
 M=np.zeros((n,n),'d')
 M[i,j]=take('<f4' if mode=='f32' else '<f2',len(i)) if full else read8(len(i),'mu' in mode or mode.startswith('eig'))
 if not mode.startswith('chol'):M[j,i]=M[i,j]
 is_factor=mode.startswith(('chol','root'))
 if not full:M[np.diag_indices(n)]=take('<f2',n) if is_factor else 1.
 if is_factor:
  M=M@M.T
  M[np.diag_indices(n)]-=RIDGE
  M=unitdiag(M)
 elif mode=='f16_psd':
  v,U=np.linalg.eigh(M)
  M=unitdiag((U*np.maximum(v,0))@U.T)
 elif mode.startswith('eig'):
  k=int(mode[3]);vals=take('<f2',k)
  U=np.column_stack([read8(n) if mode.endswith('i8') else take('<f2',n) for _ in range(k)])
  Q=np.linalg.qr(U,mode='complete')[0]
  U=Q[:,:k];V=Q[:,k:]
  a,W=np.linalg.eigh(V.T@M@V)
  floor=max(2*abs(vals[-1]),1.e-4)
  V=V@W
  M=unitdiag((U*vals)@U.T+(V*a.clip(min=floor))@V.T)
 assert pos==len(wire)
 if not np.isfinite(M).all():raise ValueError('Non-finite decoded array')
 return M.astype('f')
