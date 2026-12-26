"""Replacement implementations. No hidden FFN units are evaluated by the compact operators."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from channel_lineage import read,branch
STORE=Path('results/channel_compact');STORE.mkdir(exist_ok=True,parents=True)
EXTRA=('project','project_bias','bias','random_bias','odd_plane','odd_svd','teacher')
D=384
def parameters(a):
 b=a['center']
 W=a['W'].astype('d');O=a['V'].astype('d')
 u=W@b+a['b']
 f0=O@(u*ndtr(u))+a['c']
 M=.5*O@W
 V=a['directions']
 rnd=np.random.default_rng(745115).standard_normal((D,2))
 U=np.linalg.qr(rnd-rnd.mean(0))[0]
 l,s,r=np.linalg.svd(M,full_matrices=False)
 for name,L,H,prior in [('project',V,-V,np.zeros(D)),('project_bias',V,-V,f0),('bias',np.empty((D,0)),np.empty((D,0)),f0),('random_bias',U,-U,f0),('odd_plane',M.T@V,V,f0),('odd_svd',r[:2].T*s[:2],l[:,:2],f0)]:
  offset=prior if name=='project' else prior-(b@L)@H.T
  record=dict(L=L,H=H,offset=offset)
  if name=='project':
   Q=np.column_stack([np.ones(D)/np.sqrt(D),V])
   assert np.allclose(Q.T@Q,np.eye(3)) and np.all(abs(a['gamma'])>0)
   T=Q/a['gamma'][:,None]
   direction=T.T@a['beta']
   C=np.linalg.qr(direction[:,None],mode='complete')[0][:,1:]
   A=np.linalg.qr(T@C)[0]
   assert np.allclose(a['beta']@A,0.) and np.allclose(A.T@A,np.eye(2))
   record['kernel']=A
  np.savez_compressed(STORE/(name+'.npz'),**record)
 R=a['residual'].astype('d')
 Z=branch(R,a,a)
 assert len(R)==len(Z)==20177
 mu=R.mean(0);nu=Z.mean(0)
 R-=mu;Z-=nu
 G=R.T@R
 lam=.0001*np.trace(G)/D;G+=lam*np.eye(D)
 B=np.linalg.solve(G,R.T@Z)
 val,U=np.linalg.eigh(B.T@G@B)
 H=U[:,-2:]
 L=B@H;offset=nu-(mu@L)@H.T
 np.savez_compressed(STORE/'teacher.npz',L=L,H=H,offset=offset,ridge=lam,training=a['idx'])
def prepare(a):
 if not all((STORE/(e+'.npz')).exists() for e in EXTRA):parameters(a)
def outputs(a,R,length,inverse):
 for name in EXTRA:
  with np.load(STORE/(name+'.npz')) as z:
   L=z['L'];H=z['H'];offset=z['offset']
   if name=='project':
    Y=R-(R@L)@L.T
   elif name=='bias':Y=R+offset
   else:Y=R+(R@L)@H.T+offset
   x=read(Y,length,a)['mean'][inverse]
   del Y
   assert np.allclose((x*x).sum(1),1.,atol=2.e-6)
   if name=='project':
    gap=float(abs(x@z['kernel']).max())
    observed=float(abs(x.astype('f')@z['kernel']).max())
    assert gap<1.e-10 and observed<1.e-6
    print('Exact projected kernel',len(x),int(length.sum()),gap,observed,flush=True)
    np.savez_compressed(STORE/f"kernel_{len(x)}_{int(length.sum())}.npz",values=x@z['kernel'],f32=x.astype('f')@z['kernel'])
   yield name,x.astype('f')
