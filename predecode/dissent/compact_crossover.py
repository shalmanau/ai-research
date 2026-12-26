"""A separate random-token reference for each of the twelve frozen branches."""
from pathlib import Path
import numpy as np
from channel_synthetic import random_inputs,load_weights
from channel_branch import ff
from compact_restore import vectors,setup,ALL,DEST,load,atomic
from channel_boundary import encode,decode
from covariance import corr
from moment_order import align
import time,sys
OUT=Path('results/compact_crossover')
OUT.mkdir(exist_ok=True,parents=True)
SYN=Path('results/channel_synthetic')
SEEDS=(122317,122318,122319)
def archive(seed):return SYN/('uniform12.npz' if seed==SEEDS[0] else f'repeat{seed-SEEDS[0]}.npz')
def generate():
 import torch
 from torch.nn import functional as F
 model=load_weights();a=setup();del a['residual']
 g=load(DEST/'operators.npz')
 start=time.process_time()
 for seed in SEEDS:
  path=OUT/f'source_{seed}.npz'
  if path.exists():continue
  inputs=random_inputs('uniform12',1536,seed,model.c['vocab_size'])
  R=[];H=[];actual=[]
  key='encoder.layer.11.output.LayerNorm.'
  with torch.inference_mode():
   for batch in np.split(inputs,24):
    ids=torch.from_numpy(batch)
    mask=torch.ones(ids.shape,dtype=torch.bool)
    x,y=ff(model,ids,mask);R.append(x);H.append(y)
    states=F.layer_norm(torch.from_numpy(x+y),(384,),model.w[key+'weight'],model.w[key+'bias'],model.c['layer_norm_eps'])
    out=F.normalize(states.reshape(64,12,384).sum(1)/12,dim=1)
    if len(actual)==0:assert torch.equal(out,model.forward(ids,mask))
    actual.append(out.numpy())
  x=np.vstack(actual);key=load(archive(seed));assert key['seed']==seed
  K=corr(x);src=dict(seed=seed)
  for fmt in ['f16','f32']:
   packet=np.frombuffer(encode(K,fmt),dtype='u1')
   assert np.array_equal(packet,key[fmt])
  R=np.vstack(R).astype('d');H=np.vstack(H).astype('d')
  for edit,q in vectors(a,g,R,H,np.full(1536,12),np.arange(1536),ALL):
   if edit=='full':
    src['delta']=float(abs(q-x).max());assert src['delta']<1.e-5
    q=x
   src[edit]=np.frombuffer(encode(corr(q),'f16'),dtype='u1')
   src[edit+'_cos']=(q*x).sum(1)
   print(seed,edit,round(time.process_time()-start,1),flush=True)
  atomic(path,src)
def match():
 target=load(DEST/'calibration.npz');start=time.process_time()
 for seed in SEEDS:
  src=load(OUT/f'source_{seed}.npz')
  for e in ALL:
   path=OUT/f'order_{seed}_{e}.npz'
   if path.exists():continue
   K=decode(src[e].tobytes(),'f16')
   cases=([(j,3) for j in ALL]+[(e,i) for i in range(3)]) if seed==SEEDS[0] else [(e,3)]
   rec={}
   for t,i in cases:
    H=decode(target[f'{t}_f16_{i}'].tobytes(),'f16')
    z=align(K,H);key=f'{t}_{i}';q=z['order']
    rec[key]=q.astype('i2');rec[key+'_accepted']=int(z['passes_assignment'])
    print(seed,e,t,i,int((target['p'+str(i)][q]==np.arange(384)).sum()),round(time.process_time()-start,1),flush=True)
   atomic(path,rec)
if __name__=='__main__':
 if 'build' in sys.argv:generate()
 if 'match' in sys.argv:match()
