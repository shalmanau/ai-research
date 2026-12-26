"""Reversible output coordinates for channel calibration, no external orientation label."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.fft import dct,idct
from frame_stream import Receiver,measure
from frame_factor import fit,canonical,normalize
from frame_pilot import orientation
from frame_transfer import members,predict_task,metadata,GROUPS,save,load,ROOT as OLD
import time,sys
ROOT=Path('results/frame_orient')
ROOT.mkdir(exist_ok=True,parents=True)
CONDITIONS={'spaced':('spaced',.5),'weak':('spaced',.125),'jitter':('jitter',.5),'both':('jitter',.125)}
def protocol(tag,trial):
 idx=GROUPS.index(tag)
 if trial<3:return 361817+149*idx+18031*trial
 return 513761+149*idx+18031*(trial-3)
def make_angles(n,scheme):
 r=np.random.default_rng(315971)
 if scheme=='jitter':return (np.arange(n)+r.uniform(-.35,.35,n))*np.pi/n
 if scheme!='spaced':raise ValueError('unknown angular design')
 m=n+int(round(np.sqrt(n)))
 points=np.delete(np.arange(m),r.choice(m,m-n,replace=False))
 gaps=np.diff(np.r_[points,points[0]+m])
 if not all(not np.array_equal(gaps,np.roll(gaps,k)) for k in range(1,n)):raise ValueError('rotational symmetry')
 if not all(not np.array_equal(gaps,np.roll(gaps[::-1],k)) for k in range(n)):raise ValueError('reflection symmetry')
 return points*np.pi/m

class Reversible:
 def __init__(self,width,scheme='spaced',alpha=.5):
  self.width=width;self.n=width+2;self.scheme=scheme
  self.angle=make_angles(self.n,scheme)
  self.A=np.stack([np.cos(self.angle),np.sin(self.angle)],axis=1)
  self.h,self.tau=np.linalg.qr(self.A,mode='raw')
  for j in (0,1):self.h[j,:j]=0.;self.h[j,j]=1.
  self.U=self.reflect(np.eye(2,self.n),True).T
  self.signs=np.random.default_rng(608141).choice([-1.,1.],size=width)
  if not 0<alpha<1:raise ValueError('expected invertible asymmetry')
  self.alpha=alpha
 def reflect(self,x,reverse):
  out=x.copy()
  for j in ((1,0) if reverse else (0,1)):out-=np.outer((out@self.h[j])*self.tau[j],self.h[j])
  return out
 def encode(self,x):
  y=dct(x*self.signs,type=2,norm='ortho',axis=1,workers=1)
  z=y+self.alpha*abs(y)
  return self.reflect(np.pad(z,((0,0),(2,0))),True)
 def inverse_features(self,y):
  z=self.reflect(y,False)[:,2:]
  return z/np.where(z>=0,1+self.alpha,1-self.alpha)
 def decode(self,y):
  z=self.inverse_features(y)
  return idct(z,type=2,norm='ortho',axis=1,workers=1)*self.signs
 def recover(self,payload):
  if len(payload)!=4*self.n:raise ValueError('wrong payload')
  basis=np.frombuffer(payload,dtype='<f2').reshape(self.n,2).astype('d')
  r=Receiver(*fit(self.U,basis))
  a,_=canonical(self.U);b,_=canonical(basis)
  angle=np.sort(np.arctan2(a[:,1],a[:,0])%np.pi)
  gap=np.min(np.diff(np.r_[angle,angle[0]+np.pi]))
  b=b[r.order]
  v=orientation(a,b)
  residual=np.arccos(np.clip(abs(np.sum(a@v*b,axis=1)),0,1))
  assert np.max(abs(residual))<=np.pi/2
  return r,gap,residual
 def resolve(self,r,observed):
  if len(observed)<64:raise ValueError('orientation requires 64 observations')
  norms=np.stack([np.linalg.norm(self.inverse_features(r.restore(observed[:64],s)),axis=1) for s in (1,-1)])
  dispersion=norms.std(axis=1)/norms.mean(axis=1)
  chosen=int(np.argmin(dispersion))
  return 1-2*chosen,dispersion,norms
def simulate(tag,x,y,name,trial):
 layer=Reversible(x.shape[1],*CONDITIONS[name])
 seed=protocol(tag,trial);p,s,g=metadata(layer.n,seed)
 def distort(z):
  a=(layer.encode(z).astype('f')[:,p]*(g*s)).astype('<f2')
  assert np.isfinite(a).all()
  return a
 rx=distort(x);payload,values=measure(rx,2)
 r,gap,residual=layer.recover(payload)
 orientation_bit,disp,norms=layer.resolve(r,rx)
 alert=[r.discrepancy>=1.e-6,residual.max()>=gap*.5,disp.min()>.25*disp.max()]
 obs=distort(y)
 restored=layer.decode(r.restore(obs,orientation_bit))
 scale=np.median(norms[0 if orientation_bit==1 else 1])
 result=normalize(restored)
 oriented=result*(orientation_bit*s[0])
 delta=np.linalg.norm(result-y,axis=1)
 true_delta=np.linalg.norm(oriented-y,axis=1)
 assert np.max(abs(y[:64]-layer.decode(layer.encode(y[:64]))))<1.e-11
 data=dict(tag=tag,name=name,trial=trial,seed=seed,packet=np.frombuffer(payload,dtype='u1'),eigen=values,
           initial=r.initial.astype('i2'),order=r.order.astype('i2'),sign=r.sign.astype('i1'),gain=r.relative_gain,
           cost=r.discrepancy,gap=gap,residual=residual,dispersion=disp,orientation=orientation_bit,norms=norms,
           scale=scale,alerts=np.asarray(alert),delta=delta.astype('f'),exact_bit_delta=true_delta.astype('f'),
           fixed_pred=predict_task(tag,result,y),magnitude_error=abs(np.linalg.norm(restored,axis=1)/scale-1).astype('f'))
 if name=='both':
  path=OLD/f'{tag}_reversible_0.npz'
  if path.exists():assert np.array_equal(load(path)['packet'],data['packet'])
 return data
def run():
 started=time.process_time()
 selected=[k for k in sys.argv[1:] if k in GROUPS] or GROUPS
 tiny='--primary' in sys.argv
 for tag in selected:
  tests=[(name,i,ROOT/f'{tag}_{name}_{i}.npz') for i in range(1 if tiny else 5) for name in (['spaced'] if tiny or i else CONDITIONS)]
  work=[q for q in tests if not q[-1].exists()]
  if not work:continue
  x,y,base=members(tag)
  base_path=ROOT/f'{tag}.npz'
  if not base_path.exists():
   base['base_pred']=predict_task(tag,y,y)
   save(base_path,base)
  else:assert np.array_equal(load(base_path)['x_sha'],base['x_sha'])
  for name,i,path in work:
   q=simulate(tag,x,y,name,i)
   save(path,q)
   p,s,g=metadata(len(q['order']),q['seed']);j=q['order']
   found=(p[j]==np.arange(len(j)))&(s[j]==q['orientation']*q['sign'])
   print(tag,name,i,found.sum(),len(j),q['orientation']==s[0],'accept',not q['alerts'].any(),
         'l2 %.3g gap %.3g spread %.3g'%(np.median(q['delta']),q['residual'].max()/q['gap'],q['dispersion'].min()/q['dispersion'].max()),
         round(time.process_time()-started,1),flush=True)
if __name__=='__main__':run()
