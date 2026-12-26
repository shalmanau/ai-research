"""Absolute orientation using one live unlabeled vector after signed calibration."""
from pathlib import Path
import csv,sys,hashlib
import numpy as np
from affine_update import i8,coefficients
ROOT=Path('results')
OUT=ROOT/'affine';OUT.mkdir(parents=True,exist_ok=True)
LANG='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
CODE=('fp32','fp16','int8')
METHOD=('inverse','ones','bias','mean')
CAL=sorted(p.stem.removeprefix('main_') for p in (ROOT/'channel_polarity').glob('main_*.npz'))
assert len(CAL)==20
def get(path):
 with np.load(path) as a:return dict(a)
def build():
 target=OUT/'live.npz'
 if target.exists():return
 g=get(OUT/'e5m.npz')
 w,B=coefficients(g['gain'],g['bias']);assert B>0
 with np.load('../data/e5/massive_e5.npz') as data:
  ids=data['ru_test_ids'];assert ids.shape==(2974,)
  training=data['en_dose_ids'];assert len(set(ids)&set(training))==0
  refs=np.stack([w,np.ones(384),g['bias'],data['en_dose'].astype('d').mean(0)],axis=1)
  books=[];truth=[];counts=[];order=[];relative=[];align=[]
  for j,l in enumerate(CAL):
   z=get(ROOT/f'channel_polarity/main_{l}.npz')
   assert int(z['seed'])==734635+79*j
   s=np.random.default_rng(int(z['seed'])).choice([-1,1],size=384)
   p=z['permutation'];pi=z['order_l1']
   assert np.array_equal(np.sort(p[pi]),np.arange(384))
   f=z['l1'];assert f[0]==1
   # Fuse the known simulation, fixed sign estimate, and fixed permutation into
   # one bank of linear operations. No cross-query summation or centering.
   effective=np.empty_like(refs)
   effective[p[pi]]=refs*(s*f)[pi,None]
   books.append(effective);truth.append(s[0]);order.append((p[pi]==np.arange(384)).sum())
   counts.append(int(z['n']));relative.append(((s*f)==s[0]).sum())
   align.append((p,pi,s,f))
  bank=np.concatenate(books,1)
  packed=np.empty((20,16,3,4,len(ids)),bool);hashes=[]
  denom=[]
  for i,t in enumerate(LANG):
   x=data[t+'_test'];assert np.array_equal(ids,data[t+'_test_ids'])
   hashes.append(hashlib.sha256(x.tobytes()).hexdigest())
   code,scale=i8(x)
   for c,Y in enumerate((x.astype('d'),x.astype('<f2').astype('d'),code*scale.astype('d')[:,None])):
    score=(Y@bank).reshape(len(x),20,4)
    for j,(p,pi,s,f) in enumerate(align):
     direct=(((Y[:8,p]*s)*f)[:,pi])@refs
     assert np.allclose(direct,score[:8,j],rtol=1.e-10,atol=1.e-12)
    packed[:,i,c]=(score.transpose(1,2,0)>=0.)
    denom.append((Y@w)/B)
   print(t,'checked',flush=True)
  record=dict(cal=CAL,lang=LANG,code=CODE,method=METHOD,ids=ids,training=training,hashes=hashes,truth=truth,n=counts,
              order=order,relative=relative,bits=np.packbits(packed,axis=-1),h=np.asarray(denom).reshape(16,3,len(ids)))
 np.savez_compressed(target,**record)
def verify():
 z=get(OUT/'live.npz')
 for k,v in [('cal',CAL),('lang',LANG),('code',CODE),('method',METHOD)]:assert np.array_equal(z[k],v)
 assert len(z['ids'])==len(set(z['ids']))==2974
 assert not set(z['training'])&set(z['ids'])
 q=get(ROOT/'channel_receiver_tasks/ru.npz')
 for field,name in [('raw_sha','hashes'),('test','ids'),('training','training')]:assert np.array_equal(z[name],q[field])
 pred=np.unpackbits(z['bits'],axis=-1,count=2974).astype('?')
 assert pred.shape==(20,16,3,4,2974)
 first=z['truth']==1
 good=pred==first[:,None,None,None,None]
 records=[];groups=[]
 for j,l in enumerate(CAL):
  k=get(ROOT/f'channel_polarity/main_{l}.npz')
  s=np.random.default_rng(734635+79*j).choice([-1,1],size=384)
  assert s[0]==z['truth'][j] and k['n']==z['n'][j]
  assert z['relative'][j]==((k['l1']*s)==s[0]).sum()
  assert z['order'][j]==(k['permutation'][k['order_l1']]==np.arange(384)).sum()
  if z['order'][j]==z['relative'][j]==384:
   assert np.array_equal(good[j,:,:,0],z['h']>0)
  for c,v in enumerate(CODE):
   for m,n in enumerate(METHOD):
    for i,t in enumerate(LANG):
     r=good[j,i,c,m]
     correct=int(r.sum())
     signs=int(z['relative'][j]);all_if_positive=int(signs==384)
     records.append(dict(language=l,calibration=int(z['n'][j]),order=int(z['order'][j]),relative_to_first=signs,query=t,code=v,method=n,n=len(r),first_correct=correct,signs_correct=correct*signs+(len(r)-correct)*(384-signs),all_sign=correct*all_if_positive,all_joint=correct*all_if_positive*int(z['order'][j]==384)))
 for title,mask in [('perfect_order',z['order']==384),('main',z['n']>=400),('ko',z['cal']=='ko'),('thai',z['n']<400)]:
  for c,v in enumerate(CODE):
   for m,n in enumerate(METHOD):
    ok=good[mask,:,c,m]
    signs=z['relative'][mask,None,None]
    groups.append(dict(group=title,cases=int(mask.sum()),code=v,method=n,n=ok.size,first_correct=int(ok.sum()),signs_correct=int(np.where(ok,signs,384-signs).sum()),all_sign=int((ok&(signs==384)).sum()),all_joint=int((ok&(signs==384)&(z['order'][mask,None,None]==384)).sum())))
 for name,rows in [('rows',records),('summary',groups)]:
  with (ROOT/f'affine_live_{name}.csv').open('w') as stream:
   w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Checked',pred.size,'orientation decisions from',20,'calibrations and 47584 distinct queries.')
 print('Exact map inverse orientation errors for FP32, F16, INT8:',(z['h']<=0).sum(axis=(0,2)))
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 if '--build' in sys.argv:build()
 verify()
