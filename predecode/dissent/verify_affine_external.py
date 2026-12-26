"""Recount fresh four-encoder tests from stored scores only."""
from pathlib import Path
import numpy as np
import csv,json
ROOT=Path('results')
MODELS={'en':('all-MiniLM-L6-v2',384),'ru':('rubert-tiny2',312),'zh-CN':('bge-small-zh-v1.5',512),'ko':('multilingual-e5-small',384)}
def stats(v,key):
 return {key+'_'+k:float(q) for k,q in zip(('median','p95','max'),np.quantile(v,[.5,.95,1.],method='higher'))}
def rel(h,r):
 with np.errstate(divide='ignore',invalid='ignore'):
  return abs(1./(r*h)-1.)
def load(p):
 with np.load(p) as z:return dict(z)
def run():
 rows=[];info=[];common=None
 hashes=json.loads((ROOT/'channel_odd_models_hashes.json').read_text())
 for l,(label,d) in MODELS.items():
  a=load(ROOT/f'affine_external/{l}.npz')
  ids=a['ids']
  if common is None:common=ids
  else:assert np.array_equal(common,ids)
  assert len(ids)==len(set(ids))==2974
  y=a['neighbors'];fresh=~a['canonical']
  assert len(y)==len(fresh)==2718 and np.all((y>=0)&(y<256))
  assert len(a['gain'])==len(a['bias'])==d and np.all(a['gain']!=0.)
  assert a['B']!=0 and np.isclose((1./a['gain'])@a['bias'],a['B'])
  source=json.loads(str(a['source']));assert source['model']==label
  for k in ('config.json','model.safetensors'):assert source['files'][k]==hashes[f'../cache/{label}/{k}']
  assert a['maximum_error']<5.e-5
  r=a['radius'];assert np.all(r>0) and len(r)==len(y)
  primary=rel(a['fp32_h'],r)
  info.append(dict(language=l,model=label,d=d,torch=source['torch'],transformers=source['transformers'],dataset=str(a['dataset_sha']),weight=source['files']['model.safetensors'],tokenizer=source['files']['tokenizer.json'],bank=len(ids)-len(y),queries=len(y),shared=int((~fresh).sum()),maximum_error=float(a['maximum_error']),B=float(a['B']),min_gamma=float(abs(a['gain']).min())))
  for k in ['fp32','fp16','balanced16','pair16','int8','balanced8','pair8']:
   tag=k+'_';q=a[tag+'input'];h=a[tag+'h']
   assert int(a[tag+'bytes'])==(4*d if k=='fp32' else (2*d if k.endswith('16') else d+4))
   if k=='fp32':assert np.all(q==0)
   if k in ('fp16','int8'):assert np.all(a[tag+'changed']==0)
   error=rel(h,r)
   item=dict(language=l,codec=k,bytes=int(a[tag+'bytes']),n=len(r),fresh_n=int(fresh.sum()),reversed=int((h<=0).sum()),better_than_fp32=int((error<primary).sum()),**stats(error,'radius_rel'),**stats(q,'input'))
   if k!='fp32':item.update(**stats(a[tag+'changed'],'changes'))
   for method in ('rewrite','oracle','unchanged'):
    p=a[tag+method+'_neighbor'];e=a[tag+method+'_error']
    assert np.all((p>=0)&(p<256)) and np.all(np.isfinite(e)&(e>=0)&(e<2.00001))
    item[method+'_matches']=int((p==y).sum())
    item[method+'_fresh']=int(((p==y)&fresh).sum())
    item.update(**stats(e,method+'_l2'))
   rows.append(item)
  print(l,info[-1],flush=True)
 assert len(rows)==28
 for name,data in [('scores',rows),('models',info)]:
  with (ROOT/f'affine_external_{name}.csv').open('w') as stream:
   fields=list(dict.fromkeys(k for r in data for k in r))
   w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(data)
 print('Checked 28 settings,',sum(r['n'] for r in rows),'lengths and',3*sum(r['n'] for r in rows),'nearest IDs.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
