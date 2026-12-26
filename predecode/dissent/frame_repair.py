"""Checking locally ambiguous channel assignments from observed unit-norm traffic."""
from pathlib import Path
import numpy as np
from scipy.fft import dct,idct
from frame_stream import Receiver,measure
from frame_factor import canonical,normalize
from frame_transfer import members,predict_task,metadata,GROUPS,save,load
from frame_orient import Reversible,ROOT as PRIOR
import sys,time
ROOT=Path('results/frame_repair')
ROOT.mkdir(exist_ok=True,parents=True)

class CheckLayer(Reversible):
 def __init__(self,width,mix=True):
  super().__init__(width,'spaced',.5)
  self.mix=mix
  self.left=np.random.default_rng(810121).choice([-1.,1.],size=width)
 def encode(self,x):
  y=dct(x*self.signs,type=2,norm='ortho',axis=1,workers=1)
  z=y+self.alpha*abs(y)
  if self.mix:z=dct(z*self.left,type=2,norm='ortho',axis=1,workers=1)
  return self.reflect(np.pad(z,((0,0),(2,0))),True)
 def inverse_features(self,y):
  z=self.reflect(y,False)[:,2:]
  if self.mix:z=idct(z,type=2,norm='ortho',axis=1,workers=1)*self.left
  return z/np.where(z>=0,1.5,.5)

def export(order,oriented,gain):
 if len(order)>32767:raise ValueError('unsupported channel count')
 rid=np.asarray((order.astype('i8')+1)*oriented,dtype='<i2')
 value=np.asarray(gain,dtype='<f2')
 if not np.all(np.isfinite(value)&(value>0)):raise ValueError('unsupported numeric range')
 return rid.tobytes()+value.tobytes()
def unpack(data,n):
 if len(data)!=4*n:raise ValueError('incorrect length')
 rid=np.frombuffer(data,dtype='<i2',count=n).astype('i8')
 g=np.frombuffer(data,dtype='<f2',offset=2*n).astype('d')
 j=abs(rid)-1
 if not np.array_equal(np.sort(j),np.arange(n)) or not np.all(np.isfinite(g)&(g>0)):raise ValueError('corrupt calibration')
 return j,np.sign(rid),g
def apply(layer,data,y):
 j,s,g=unpack(data,layer.n)
 return normalize(layer.decode(y[:,j]*(s/g)))

def calibrate(layer,observed):
 # No information about the underlying channel is supplied here.
 k=layer.n
 if len(observed)<128 or observed.shape[1]!=k:raise ValueError('incorrect calibration shape')
 payload,eigen=measure(observed,2)
 r,gap,residual=layer.recover(payload)
 first,disps,orientation_norms=layer.resolve(r,observed)
 v=observed[:128].astype('d')
 u,a=canonical(layer.U)
 h,_=canonical(np.frombuffer(payload,dtype='<f2').reshape(k,2).astype('d'))
 angle=np.arctan2(u[:,1],u[:,0])%np.pi
 it=np.argsort(angle);jt=np.roll(it,-1)
 def angular(x,i,j):return np.arccos(np.clip(abs((x[i]*x[j]).sum(1)),0.,1.))
 relative=angular(h,r.order[it],r.order[jt])/angular(u,it,jt)
 keys=np.argsort(relative,kind='stable')
 shortlist=keys[relative[keys]<.8][:96]
 order=r.order.copy();sign=r.sign*first;gain=r.relative_gain.copy()
 before=export(order,sign,gain)
 def swap(idx):
  i,j=it[idx],jt[idx]
  polarity=1 if u[i]@u[j]>0 else -1
  order[i],order[j]=order[j],order[i]
  sign[i],sign[j]=polarity*sign[j],polarity*sign[i]
  gain[i],gain[j]=gain[j]*(a[j]/a[i]),gain[i]*(a[i]/a[j])
 def spread(factor=1):
  z=layer.inverse_features(v[:,order]*((factor*sign)/gain))
  n=np.linalg.norm(z,axis=1).reshape(2,64)
  return n.std(1)/n.mean(1)
 def better(proposal,current):
  return (proposal<current).all() and np.prod(proposal)<.98**2*np.prod(current)
 current=spread()
 initial=current.copy()
 audits=[]
 for idx in shortlist:
  swap(idx);trial=spread()
  keep=better(trial,current)
  audits.append([it[idx],jt[idx],relative[idx],*current,*trial,float(keep)])
  if keep:current=trial
  else:swap(idx)
 opposite=spread(-1)
 ok=bool((current<.0003).all() and (opposite>4*current).all())
 out=export(order,sign,gain)
 # This corruption check follows output selection and cannot affect the exported state.
 ratio2=angular(h,order[it],order[jt])/angular(u,it,jt)
 weakest=np.argmin(ratio2)
 swap(weakest);forced=spread();swapped=order.copy();undo=better(current,forced)
 return dict(data=np.frombuffer(out,dtype='u1'),before=np.frombuffer(before,dtype='u1'),packet=np.frombuffer(payload,dtype='u1'),
             orientation=first,orientation_norms=orientation_norms,dispersion=disps,eigen=eigen,initial_spread=initial,spread=current,
             opposite=opposite,accepted=int(ok),forced=forced,forced_id=[it[weakest],jt[weakest]],undo=int(undo),
             trace=np.asarray(audits,dtype='d').reshape(-1,8),angular=relative,residual=residual,gap=gap)
def channel_seed(tag,trial):
 return (361817 if trial<3 else 779381)+149*GROUPS.index(tag)+18031*(trial%3)
def one(tag,x,y,name,trial):
 layer=CheckLayer(x.shape[1],name=='mixed')
 seed=channel_seed(tag,trial)
 p,s,g=metadata(layer.n,seed)
 def distort(z):
  a=(layer.encode(z).astype('f')[:,p]*(g*s)).astype('<f2')
  assert np.isfinite(a).all()
  return a
 q=calibrate(layer,distort(x))
 a=distort(y);result=apply(layer,q['data'].tobytes(),a)
 before=apply(layer,q['before'].tobytes(),a)
 assert np.max(abs(y[:64]-layer.decode(layer.encode(y[:64]))))<1.e-11
 q.update(tag=tag,name=name,trial=trial,seed=seed,delta=np.linalg.norm(result-y,axis=1).astype('f'),
          initial_delta=np.linalg.norm(before-y,axis=1).astype('f'),fixed_pred=predict_task(tag,result,y))
 if name=='plain':
  path=PRIOR/f'{tag}_spaced_0.npz'
  if path.exists():assert np.array_equal(load(path)['packet'],q['packet'])
 return q
def run():
 started=time.process_time()
 selected=[k for k in sys.argv[1:] if k in GROUPS] or GROUPS
 tiny='--primary' in sys.argv
 for tag in selected:
  tests=[(name,i,ROOT/f'{tag}_{name}_{i}.npz') for i in range(1 if tiny else 5) for name in (['mixed'] if tiny or i else ['mixed','plain'])]
  work=[q for q in tests if not q[-1].exists()]
  if not work:continue
  x,y,base=members(tag)
  base_path=ROOT/f'{tag}.npz'
  if not base_path.exists():
   base['base_pred']=predict_task(tag,y,y)
   save(base_path,base)
  else:assert np.array_equal(load(base_path)['x_sha'],base['x_sha'])
  for name,i,path in work:
   q=one(tag,x,y,name,i);save(path,q)
   n=x.shape[1]+2;p,s,g=metadata(n,q['seed'])
   def hits(key):
    j,r,_=unpack(q[key].tobytes(),n)
    return int(((p[j]==np.arange(n))&(s[j]==r)).sum())
   print(tag,name,i,hits('before'),hits('data'),n,'accept',q['accepted'],'shortlist',len(q['trace']),
         'l2 %.3g spread %.3g'%(np.median(q['delta']),q['spread'].max()),'undo',q['undo'],round(time.process_time()-started,1),flush=True)
if __name__=='__main__':run()
