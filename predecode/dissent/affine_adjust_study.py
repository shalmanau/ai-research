"""Fixed scalar-neighbor study, conventional payloads only."""
from affine_update import normalize
from affine_rotation import representations,get,TAGS,MAIN
from affine_adjust import brackets,interval,adjust
from pathlib import Path
import numpy as np
import time,sys
OUT=Path('results/affine_adjust');OUT.mkdir(parents=True,exist_ok=True)
def cases(y,w,B,r,k,a):
 goal=B/r
 if k=='fp32':v=y+np.outer((goal-y@w)/(w@w),w)
 else:v=y
 edges=brackets(v,k);lo,hi,q,scale=edges
 a[k+'_mean_width']=(hi-lo).mean(1)
 yield 'nearest',q,q,scale
 for name in (['actual'] if k=='fp32' else ['measured','actual']):
  offset=np.zeros(len(y)) if name=='measured' else goal-v@w
  z,bound,excess=interval(v,w,edges,offset)
  key=k+'_'+name
  a[key+'_bound']=bound;a[key+'_excess']=excess
  error=abs((v-z)@w+offset)
  tol=1.e-10*np.maximum(1.,np.abs(v-z)@abs(w))
  assert np.all(error<=bound+tol)
  yield name,z,q,scale
  for label,pair in [('single',False),('pair',True)]:
   if label=='single' and name=='measured':continue
   fixed,steps=adjust(v,w,edges,z,offset,pair)
   a[key+'_'+label+'_steps']=steps
   assert np.all(abs((v-fixed)@w+offset)<=error+tol)
   yield name+'_'+label,fixed,q,scale

def one(tag):
 z=get(MAIN/(tag+'.npz'))
 path=OUT/(tag+'.npz')
 if path.exists():return
 start=time.process_time()
 raw,x,u,strip,donor=representations(tag,z)
 a={k:z[k] for k in ('queries','bank','source_sha','B')}
 g,b=z['gain'],z['bias'];w=1./g;B=float(w@b)
 if B==0:
  np.savez_compressed(path,**a);print(tag,'zero B',flush=True);return
 y=x[256:];r=z['radius'][256:]
 for k in ['fp16','int8','fp32']:
  for mode,q,nearest,s in cases(y,w,B,r,k,a):
   key=k+'_'+mode+'_'
   if k=='int8':
    S=s.astype('d')[:,None]
    codes=np.rint(q/S).astype('i1')
    assert np.array_equal(q,codes*S)
   else:assert np.array_equal(q,q.astype('f2' if k=='fp16' else 'f4'))
   a[key+'h']=h=q@w/B
   a[key+'dist']=np.linalg.norm(q-y,axis=1)
   a[key+'changed']=(q!=nearest).sum(1).astype('int16')
   a[key+'projection_error']=(q-y)@w
   a[key+'residual']=h*B-B/r
   previous={('fp16','nearest'):'fp16',('fp16','measured'):'balanced16',('int8','nearest'):'int8',('int8','measured'):'balanced8'}.get((k,mode))
   if previous:assert np.allclose(z[previous+'_h'],h)
   for edit,t,g2,b2 in [('strip',strip,np.ones(384),np.zeros(384)),('donor',donor,z['donor_gain'],z['donor_bias'])]:
    ratio=g2/g
    new=normalize(q*ratio+h[:,None]*(b2-b*ratio))
    a[key+edit+'_neighbor']=(new@t[:256].T).argmax(1).astype('int16')
    a[key+edit+'_error']=np.linalg.norm(new-t[256:],axis=1)
    if previous:assert np.array_equal(z[previous+'_'+edit+'_neighbor'][-1],a[key+edit+'_neighbor'])
   print(tag,k,mode,round(time.process_time()-start,1),flush=True)
 tmp=OUT/(tag+'.partial.npz')
 np.savez_compressed(tmp,**a);tmp.replace(path)
def run():
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for t in TAGS:
  if len(sys.argv)>1 and t not in sys.argv[1:]:continue
  one(t)
if __name__=='__main__':run()
