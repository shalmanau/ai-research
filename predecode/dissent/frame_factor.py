"""Public embedding expansion and a two-column interoperability diagnostic."""
import numpy as np
from pathlib import Path
import time,csv
from frame_pilot import solve,frame,normalize
def code(d,k,kind,seed=315971):
 n=d+k if kind=='expand' else d
 rng=np.random.default_rng(seed)
 if k==2:
  alpha=(np.arange(n)+rng.uniform(-.35,.35,n))*np.pi/n
  A=np.stack([np.cos(alpha),np.sin(alpha)],axis=1)
 else:A=normalize(rng.standard_normal((n,k)))
 h,tau=np.linalg.qr(A,mode='raw')
 H=h.copy()
 for j in range(k):
  H[j,:j]=0.;H[j,j]=1.
 def apply(X,reverse):
  out=X.copy()
  for j in (range(k-1,-1,-1) if reverse else range(k)):
   out-=np.outer((out@H[j])*tau[j],H[j])
  return out
 U=apply(np.eye(k,n),True).T
 def forward(X):
  if kind=='expand':
   return apply(np.pad(X,((0,0),(k,0))),True)
  return normalize(X-(X@U)@U.T)
 def inverse(Y):
  if kind=='expand':return apply(Y,False)[:,k:]
  return Y
 return U,forward,inverse

def canonical(X):
 result=X.copy()
 weight=np.ones(len(X))
 for iteration in range(80):
  div=np.linalg.norm(result,axis=1)
  if min(div)<1.e-20:raise ValueError('zero or nearly zero row')
  weight/=div
  result/=div[:,None]
  vals,V=np.linalg.eigh(result.T@result)
  result=(result@V/np.sqrt(vals))@V.T
  if max(vals)-min(vals)<1.e-10:break
 div=np.linalg.norm(result,axis=1)
 return result/div[:,None],weight/div

def packet(X,k):
 nrm=np.linalg.norm(X.astype('d'),axis=0)
 if min(nrm)<=0:raise ValueError('zero channel')
 Y=X.astype('d')/nrm
 v,V=np.linalg.eigh(Y.T@Y)
 frame=np.linalg.qr(V[:,:k]/nrm[:,None])[0]
 return frame,v[:k+3]

def fit(U,raw):
 H=raw.astype('d')
 A,s=canonical(U);B,t=canonical(H)
 pi,sign,prior,cost=solve(A,B,scale=False)
 gains=t[pi]/s
 gains/=np.exp(np.log(gains).mean())
 # Use the first observed channel as an absolute sign reference.
 sign*=sign[np.argmin(pi)]
 return pi,sign,gains,prior,cost

def run():
 start=time.process_time()
 with np.load('../data/e5/massive_e5.npz') as data:
  tests={'normal':normalize(np.random.default_rng(415765).standard_normal((1792,384))),
         'en':np.vstack([data['en_train'],data['en_validation'][:256]]).astype('d')}
  assert not set(data['en_train_ids'])&set(data['en_validation_ids'][:256])
 rows=[]
 for t,X in tests.items():
  for kind in ('expand','project'):
   for k in (2,4,8):
    U,enc,dec=code(384,k,kind);Y=enc(X);n=len(U)
    old,F=frame(384,k,kind)
    assert np.max(abs(old-U))<1.e-12
    expected=X@F.T
    if kind=='project':expected=normalize(expected)
    assert np.max(abs(Y-expected))<1.e-12
    target=dec(Y)[1536:]
    if kind=='expand':
     assert np.max(abs(X[1536:]-target))<1.e-12
     assert np.max(abs(Y[1536:]@Y[:1536].T-X[1536:]@X[:1536].T))<1.e-12
    rng=np.random.default_rng(264583)
    p=rng.permutation(n);s=rng.choice([-1,1],size=n);a=np.exp(rng.uniform(-2,2,n))
    for wire in ('f4','f2'):
     H=(Y[:,p]*(s*a)).astype(wire)
     V,v=packet(H[:1536],k)
     for fmt in ('f8','f4','f2'):
      W=V.astype(fmt)
      pi,sign,gains,prior,cost=fit(U,W)
      hits=p[pi]==np.arange(n);anchor=sign*s[0]
      ok=anchor==s[pi]
      truegain=a[pi]/np.exp(np.log(a).mean())
      gerr=abs(gains/truegain-1.)
      Z=normalize(dec(H[1536:,pi]*(anchor/gains)))
      delta=np.linalg.norm(Z-normalize(target),axis=1)
      rows.append(dict(corpus=t,kind=kind,k=k,n=n,wire=wire,fmt=fmt,bytes=W.nbytes,init=int((p[prior]==np.arange(n)).sum()),
        hits=int(hits.sum()),relative=int(max((hits&ok).sum(),(hits&~ok).sum())),signed=int((hits&ok).sum()),cost=cost,weak=v[k-1],next=v[k],
        gain50=np.median(gerr),gain_max=gerr.max(),l250=np.median(delta),l2_max=max(delta)))
      print(t,kind,k,wire,fmt,n,rows[-1]['hits'],rows[-1]['signed'],'gain %.3g l2 %.3g max %.3g'%(np.median(gerr),np.median(delta),delta.max()),round(time.process_time()-start,1),flush=True)
 with open('results/frame_factor.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
