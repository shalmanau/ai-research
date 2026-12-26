"""Public fixed output frames for testing label recovery in numerical inference pipelines."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import csv,time
def normalize(x):
 norm=np.linalg.norm(x,axis=1)
 if min(norm)<=1.e-15:raise ValueError('zero row')
 return x/norm[:,None]
def frame(d,k,kind,seed=315971):
 n=d+k if kind=='expand' else d
 rng=np.random.default_rng(seed)
 if k==2:
  alpha=(np.arange(n)+rng.uniform(-.35,.35,n))*np.pi/n
  B=np.stack([np.cos(alpha),np.sin(alpha)],axis=1)
 else:B=normalize(rng.standard_normal((n,k)))
 R=np.linalg.qr(B,mode='complete')[0]
 U=R[:,:k]
 F=R[:,k:] if kind=='expand' else np.eye(d)-U@U.T
 return U,F
def prepare(X,k,kind,frame_seed=315971):
 U,F=frame(X.shape[1],k,kind,frame_seed)
 Y=X@F.T
 if kind=='project':Y=normalize(Y)
 assert np.max(abs(Y@U))<1.e-10
 if kind=='expand':assert np.max(abs(F.T@F-np.eye(len(F.T))))<1.e-10
 return U,F,Y
def reader(K,k):
 values,V=np.linalg.eigh(K)
 return V[:,:k],values
def tyler(X,steps=80):
 Z=normalize(X)
 for _ in range(steps):
  values,V=np.linalg.eigh(Z.T@Z)
  if min(values)<=1.e-14:raise ValueError('singular row scatter')
  Z=normalize((Z@V/np.sqrt(values))@V.T)
  if max(values)-min(values)<1.e-10:break
 return Z
def orientation(A,H):
 # Fit a global orthogonal transform to a provisional point assignment, ignoring axis signs.
 products=(A[:,:,None]*H[:,None,:]).reshape(len(A),-1)
 U=np.linalg.eigh(products.T@products)[1][:,-1].reshape(A.shape[1],-1)
 l,_,r=np.linalg.svd(U)
 return l@r
def cyclic(A,H):
 a=np.arctan2(A[:,1],A[:,0])%np.pi
 h=np.arctan2(H[:,1],H[:,0])%np.pi
 ia=np.argsort(a);ih=np.argsort(h)
 key=np.arange(len(a))
 best=-np.inf
 for sign in (-1,1):
  js=ih[(sign*key[None,:]+key[:,None])%len(a)]
  e=np.exp(2j*(h[js]-sign*a[ia][None,:]))
  score=abs(e.sum(1));j=np.argmax(score)
  if score[j]>best:
   best=score[j];chosen=js[j][np.argsort(ia)]
 return chosen
def solve(U,V,steps=8,scale=True):
 A,H=(tyler(U),tyler(V)) if scale else (normalize(U),normalize(V))
 if U.shape[1]==2:pi=cyclic(A,H)
 else:
  sa=np.sort(abs(A@A.T),axis=1);sh=np.sort(abs(H@H.T),axis=1)
  pi=linear_sum_assignment(cdist(sa,sh,'sqeuclidean'))[1]
 initial=pi.copy()
 for _ in range(steps):
  O=orientation(A,H[pi])
  kernel=A@O@H.T
  proposal=linear_sum_assignment(-abs(kernel))[1]
  if np.array_equal(pi,proposal):break
  pi=proposal
 O=orientation(A,H[pi])
 dots=np.sum((A@O)*H[pi],axis=1)
 return pi,np.where(dots>=0,1,-1),initial,float(np.mean(1.-abs(dots)))
def packet(Y,seed,centered):
 rng=np.random.default_rng(seed);n=Y.shape[1]
 p=rng.permutation(n);s=rng.choice([-1,1],size=n);a=np.exp(rng.uniform(-2,2,n))
 X=Y[:,p]*(s*a)
 if centered:X-=X.mean(0)
 Z=normalize(X.T)
 return Z@Z.T,p,s,a
def run():
 start=time.process_time()
 with np.load('../data/e5/massive_e5.npz') as data:
  tests={'normal':normalize(np.random.default_rng(415765).standard_normal((1536,384))),'en':data['en_train'].astype('d')}
 rows=[]
 for t,X in tests.items():
  for kind in ('expand','project'):
   for k in (2,4,8):
    U,F,Y=prepare(X,k,kind)
    for center in (True,False):
     K,p,s,a=packet(Y,264583,center)
     for fmt in ('f8','f4','f2'):
      matrix=K.astype(fmt).astype('d')
      V,v=reader(matrix,k)
      pi,sign,prior,cost=solve(U,V)
      hits=(p[pi]==np.arange(len(U)));sgn=(sign==s[pi])
      rows.append(dict(corpus=t,kind=kind,k=k,center=int(center),fmt=fmt,n=len(U),init=int((p[prior]==np.arange(len(U))).sum()),
                       hits=int(hits.sum()),signed=int(max((hits&sgn).sum(),(hits&~sgn).sum())),cost=cost,weak=v[k-1],next=v[k]))
      print(t,kind,k,int(center),fmt,len(U),rows[-1]['init'],rows[-1]['hits'],rows[-1]['signed'],'weak %.2g next %.2g'%(v[k-1],v[k]),round(time.process_time()-start,1),flush=True)
 with open('results/frame_pilot.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
