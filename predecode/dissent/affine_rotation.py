"""Measure rotations and two raw embedding baselines at identical F16 byte count."""
from pathlib import Path
import numpy as np
from affine_update import normalize,f16
import hashlib,time,sys
OUT=Path('results/affine_rotation');OUT.mkdir(parents=True,exist_ok=True)
MAIN=Path('results/affine')
TAGS=('e5m','base','para','en2','en1','mini','bge')
def get(file):
 with np.load(file) as z:return dict(z)
def representations(tag,main):
 import torch
 from torch.nn import functional as F
 a=get(Path('data/lineage')/(tag+'.npz'))
 ids=np.r_[main['bank'],main['queries']]
 order=np.argsort(a['idx'])[np.searchsorted(np.sort(a['idx']),ids)]
 assert np.array_equal(a['idx'][order],ids)
 value=lambda k:torch.from_numpy(a[k])
 with torch.inference_mode():
  x=[]
  for r in torch.split(value('residual'),512):
   h=F.gelu(F.linear(r,value('W'),value('b')))
   x.append(r+F.linear(h,value('V'),value('c')))
  z=torch.cat(x);n=a['length'].tolist()
  def make(g,b):
   y=F.layer_norm(z,(384,),torch.tensor(g,dtype=torch.float32),torch.tensor(b,dtype=torch.float32),1.e-12)
   u=torch.stack([q.mean(dim=0) for q in y.split(n)])
   return u.numpy().astype('d')[order],F.normalize(u,dim=1).numpy().astype('d')[order]
  raw,y=make(a['gamma'],a['beta'])
  base,strip=make(np.ones(384),np.zeros(384))
  _,donor=make(main['donor_gain'],main['donor_bias'])
 assert hashlib.sha256(y.tobytes()).hexdigest()==main['source_sha']
 assert np.array_equal(np.linalg.norm(raw,axis=1),main['radius'])
 return raw,y,base,strip,donor

def householder(w):
 """An O(d) reflection determined by the old gains, no training samples."""
 u=normalize(w)
 t=1 if w[0]>=0 else -1
 v=u.copy();v[0]+=t;v=normalize(v)
 def apply(y):return y-2.*np.outer(y@v,v)
 def forward(y):
  val=apply(y)
  # This is the same coordinate formula with much better cancellation behavior.
  val[:,0]=-t*(y@u)
  return val
 return forward,apply,-t

def codecs(y,raw,base,g,b,archive):
 r=np.linalg.norm(raw,axis=1)
 w=1./g;B=float(w@b)
 h=lambda q:(q@w)/B if B else None
 def rnd(q):
  packet=q.astype('<f2');assert packet.shape==y.shape and packet.nbytes==768*len(y)
  return packet.astype('d')
 q=rnd(y)
 yield 'fp16',q,q,h(q),'unit'
 q=f16(y,w)[0].astype('d')
 yield 'balanced16',q,q,h(q),'unit'
 reflect,inv,t=householder(np.random.default_rng(795113).standard_normal(len(g)))
 q=rnd(reflect(y));x=inv(q)
 yield 'random',q,x,h(x),'unit'
 reflect,inv,t=householder(w)
 origin=reflect(y)
 assert abs(inv(origin)-y).max()<1.e-11
 c=t*B/np.linalg.norm(w)
 q=rnd(origin)
 yield 'rotation',q,inv(q),q[:,0]/c if c else None,'unit'
 floor=2**-10*np.sqrt(g@g+b@b)
 shift=np.copysign(max(abs(c),floor),c if c else 1.)
 archive['c']=c;archive['shift']=shift;archive['floor']=floor
 ideal=origin.copy();ideal[:,0]=c/r
 shifted=origin.copy();shifted[:,0]=shift/r
 expected=(shift**2-c**2)*np.outer(1./r[256:],1./r[:256])
 delta=shifted[256:]@shifted[:256].T-ideal[256:]@ideal[:256].T
 assert np.max(abs(delta-expected))<1.e-12
 archive['shift_effect']=np.abs(expected).max(1)
 q=rnd(shifted);x=q.copy();estimate=x[:,0]/shift;x[:,0]=c*estimate
 yield 'shifted',q,inv(x),estimate,'unit'
 j=int(np.argmax(abs(w)));z=y.copy();z[:,j]=r
 stored=rnd(z);estimate=1./stored[:,j].copy()
 stored[:,j]=0.;stored[:,j]=(B*estimate-stored@w)/w[j]
 yield 'replace',normalize(stored),stored,estimate,'unit'
 pooled=rnd(raw)
 yield 'raw',normalize(pooled),pooled,1./np.linalg.norm(pooled,axis=1),'pooled'
 tokens=rnd(base)
 yield 'pre',normalize(tokens*g+b),tokens,1./np.linalg.norm(tokens*g+b,axis=1),'pre'

def one(tag):
 start=time.process_time();z=get(MAIN/(tag+'.npz'))
 raw,y,base,strip,donor=representations(tag,z)
 r=z['radius'][256:];g=z['gain'];b=z['bias']
 ref=y[256:]@y[:256].T
 a=dict(queries=z['queries'],bank=z['bank'],original=ref.argmax(1).astype('int16'),source_sha=z['source_sha'])
 for name,old,x,h,style in codecs(y,raw,base,g,b,a):
  scores=old[256:]@old[:256].T
  a[name+'_original']=scores.argmax(1).astype('int16')
  a[name+'_maxdot']=np.abs(scores-ref).max(1)
  a[name+'_mad']=np.abs(scores-ref).mean(1)
  if h is None:continue
  a[name+'_inverse']=h[256:]
  for edit,q,g2,b2 in [('strip',strip,np.ones(384),np.zeros(384)),('donor',donor,z['donor_gain'],z['donor_bias'])]:
   bank,t=q[:256],q[256:]
   assert np.array_equal((t@bank.T).argmax(1),z[edit+'_reference'])
   scale=g2/g;offset=b2-scale*b
   if style=='unit':new=normalize(x[256:]*scale+h[256:,None]*offset)
   elif style=='pooled':new=normalize(x[256:]*scale+offset)
   elif style=='pre':new=normalize(x[256:]*g2+b2)
   else:raise KeyError(style)
   a[name+'_'+edit+'_neighbor']=(new@bank.T).argmax(1).astype('int16')
   a[name+'_'+edit+'_error']=np.linalg.norm(new-t,axis=1)
   if name in ('fp16','balanced16','replace'):
    assert np.array_equal(a[name+'_'+edit+'_neighbor'],z[name+'_'+edit+'_neighbor'][-1])
    assert np.allclose(a[name+'_'+edit+'_error'],z[name+'_'+edit+'_error'][-1],rtol=1.e-5,atol=1.e-10)
  print(tag,name,round(time.process_time()-start,1),flush=True)
 path=OUT/(tag+'.partial.npz')
 np.savez_compressed(path,**a);path.replace(OUT/(tag+'.npz'))
def run():
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for tag in TAGS:
  if len(sys.argv)>1 and tag not in sys.argv[1:]:continue
  if not (OUT/(tag+'.npz')).exists():one(tag)
if __name__=='__main__':run()
