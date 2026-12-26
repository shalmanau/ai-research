"""Recompute exact FP32 tokenwise LayerNorm changes, then test vector-only edits."""
from pathlib import Path
import numpy as np
from affine_update import normalize, coefficients, rewrite, inverse_radius, f16, i8
import hashlib,unicodedata,time,sys,json
ROOT=Path('results')
OUT=ROOT/'affine';OUT.mkdir(exist_ok=True,parents=True)
ARCHIVE=Path('data/lineage')
TAGS=('e5m','base','para','en2','en1','mini','bge')
CODECS=('fp32','fp16','balanced16','int8','balanced8','extra','replace')
EDITS=('strip','donor')
ESTIMATORS=('unchanged','gain','unit','mean','oracle','rewrite')
D=384

def names(tag):
 with np.load(ARCHIVE/(tag+'.npz')) as z:
  return z['gamma'].astype('d'),z['beta'].astype('d')

def direct(tag):
 import torch as t
 import torch.nn.functional as F
 from kaggle_e5 import examples
 with np.load(ARCHIVE/(tag+'.npz')) as z:
  params={k:t.from_numpy(z[k]) for k in ('residual','W','b','V','c','gamma','beta')}
  lens=z['length'];idx=z['idx'];metadata=json.loads(str(z['meta']))
 assert np.all(lens>0) and lens.sum()==len(params['residual'])
 assert all(v.dtype==t.float32 for v in params.values())
 _,ids,txt,h=next(a for a in examples('en','train',Path('data')) if a[0]=='en_dose')
 assert h==metadata['corpus'] and len(ids)==len(idx)==len(set(idx))==1536 and set(ids)==set(idx)
 key=np.random.default_rng(632487).permutation(np.sort(idx))
 order=np.argsort(idx)[np.searchsorted(np.sort(idx),key)]
 assert np.array_equal(idx[order],key)
 text={int(i):s for i,s in zip(ids,txt)}
 clean=lambda s:' '.join(unicodedata.normalize('NFKC',s).casefold().split())
 src=set(text[int(i)] for i in key[:256]);src_c=set(map(clean,src))
 overlap=np.array([text[int(i)] in src for i in key[256:]])
 canon=np.array([clean(text[int(i)]) in src_c for i in key[256:]])
 with t.inference_mode():
  R=params['residual']
  X=t.empty_like(R)
  for start in range(0,len(R),512):
   sl=slice(start,start+512)
   H=F.gelu(F.linear(R[sl],params['W'],params['b']))
   X[sl]=R[sl]+F.linear(H,params['V'],params['c'])
  def process(g,b):
   H=F.layer_norm(X,(D,),t.from_numpy(g.astype('f')),t.from_numpy(b.astype('f')),eps=1.e-12)
   pooled=t.stack([v.mean(0) for v in t.split(H,lens.tolist())])
   return H.numpy(),pooled.numpy()[order].astype('d'),F.normalize(pooled,dim=1).numpy()[order].astype('d')
  g,b=names(tag);gd,bd=names('bge' if tag=='e5m' else 'e5m')
  U,u,strip=process(np.ones(D),np.zeros(D))
  _,z,x=process(g,b)
  _,_,donor=process(gd,bd)
  ucheck=u[np.argsort(order)]
  starts=np.r_[0,np.cumsum(lens)[:-1]]
  squares=np.mean(np.square(U.astype('d')-np.repeat(ucheck,lens,axis=0)),axis=1)
  spread=(np.add.reduceat(squares,starts)/lens)[order]
  assert np.max(abs(1.-(u*u).mean(1)-spread))<2.e-5
  assert abs(u.sum(1)).max()<1.e-3
  error=0.
  if tag=='e5m':
   with np.load('../data/e5/massive_e5.npz') as e:
    labels=e['en_dose_ids']
    assert np.array_equal(labels,ids)
    other=e['en_dose'][np.argsort(ids)[np.searchsorted(np.sort(ids),key)]].astype('d')
   error=abs(x-other).max()
   assert error<5.e-5
  archive=dict(queries=key[256:],bank=key[:256],duplicate=overlap,canonical=canon,check_max=error,
               gain=g,bias=b,donor_gain=gd,donor_bias=bd,dispersion=spread[256:],radius=np.linalg.norm(z,axis=1),length=lens[order][256:],source_sha=hashlib.sha256(x.tobytes()).hexdigest())
  target=dict(strip=(strip,np.ones(D),np.zeros(D)),donor=(donor,gd,bd))
 return x[256:],archive,target

def codes(x,r,w,B):
 n=len(x);assert x.shape==(n,D)
 near=x.astype('<f2')
 as64=lambda v:v.astype('d')
 yield 'fp32',x,4*D,None,None,None
 yield 'fp16',as64(near),2*D,None,None,as64(near)
 rounded,bound=f16(x,w)
 assert rounded.nbytes==n*D*2
 yield 'balanced16',as64(rounded),2*D,None,bound,as64(near)
 first,scale=i8(x)
 second,also,k=i8(x,w)
 assert np.array_equal(scale,also) and second.nbytes+also.nbytes==n*(D+4)
 base=as64(first)*as64(scale)[:,None]
 yield 'int8',base,D+4,None,None,base
 yield 'balanced8',as64(second)*as64(also)[:,None],D+4,None,k,base
 scalar=r.astype('<f2')
 assert np.isfinite(scalar).all() and np.all(scalar>0)
 inv=1./as64(scalar)
 yield 'extra',as64(near),2*D+2,inv,None,as64(near)
 # Only the stored 383 channels, the stored F16 scalar and known weights enter decoding.
 drop=int(np.argmax(abs(w)))
 storage=near.copy();storage[:,drop]=scalar
 assert storage.nbytes==n*D*2
 y=as64(storage)
 inv=1./y[:,drop].copy();y[:,drop]=0.
 y[:,drop]=(B*inv-y@w)/w[drop]
 yield 'replace',y,2*D,inv,None,as64(near)

def one(tag):
 start=time.process_time()
 x,a,targets=direct(tag)
 g,b=a['gain'],a['bias']
 assert np.all(g!=0.)
 w=1./g;B=float(w@b)
 a['B']=B;a['weight_norm']=np.linalg.norm(w)
 r=a['radius'][256:];constant=1./a['radius'][:256].mean()
 print('source',tag,'B',B,'dot-norm',a['weight_norm'],'overlap',a['canonical'].sum(),'stage',round(time.process_time()-start,1),flush=True)
 a['exact_projection']=x@w
 for edit,(t,_,_) in targets.items():
  bank=t[:256]
  a[edit+'_reference']=(t[256:]@bank.T).argmax(1).astype('int16')
 for c,q,size,extra,bound,near in codes(x,r,w,B):
  key=c+'_'
  assert q.shape==x.shape and np.isfinite(q).all()
  a[key+'bytes']=size
  a[key+'projection_error']=(q-x)@w
  a[key+'original_error']=np.linalg.norm(q-x,axis=1)
  if near is not None:a[key+'changed']=(q!=near).sum(1).astype('int16')
  if bound is not None:
   a[key+'bound']=bound
   error=abs(a[key+'projection_error'])
   roundoff=1.e-10*np.maximum(1.,np.abs(q-x)@np.abs(w))
   assert np.all(error<=bound+roundoff),(tag,c,(error-bound).max())
  h=extra if extra is not None else (inverse_radius(q,g,b) if B!=0 else None)
  if h is not None:
   a[key+'h']=h
   with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
    u=(q/h[:,None]-b)/g
    a[key+'spread_estimate']=1.-np.square(u).mean(1)
  for edit,(t,newg,newb) in targets.items():
   bank=t[:256]
   ratio=newg/g
   gain=q*ratio
   shift=newb-ratio*b
   pred=dict(unchanged=normalize(q),gain=normalize(gain),unit=normalize(gain+shift),
             mean=normalize(gain+constant*shift),oracle=normalize(gain+(1./r)[:,None]*shift))
   if h is not None:
    pred['rewrite']=normalize(gain+h[:,None]*shift)
    if extra is None:assert np.allclose(pred['rewrite'],rewrite(q,g,b,newg,newb),atol=1.e-11)
   assert list(pred)==list(ESTIMATORS if h is not None else ESTIMATORS[:-1])
   z=np.concatenate(list(pred.values()))
   nn=(z@bank.T).argmax(1).reshape(len(pred),len(q))
   err=np.linalg.norm(z.reshape(len(pred),len(q),D)-t[None,256:,:],axis=2)
   a[key+edit+'_neighbor']=nn.astype('int16')
   a[key+edit+'_error']=err.astype('f')
  print(tag,c,'seconds',round(time.process_time()-start,1),flush=True)
 path=OUT/(tag+'.npz');pending=OUT/(tag+'.partial.npz')
 np.savez_compressed(pending,**a)
 pending.replace(path)

def run():
 import torch as t
 t.set_num_threads(1);t.set_num_interop_threads(1)
 for tag in TAGS:
  if len(sys.argv)>1 and tag not in sys.argv[1:]:continue
  if not (OUT/(tag+'.npz')).exists():one(tag)
if __name__=='__main__':run()
