"""Recount all affine study norms, scalar controls and retrieval agreements."""
from pathlib import Path
import numpy as np
import csv,sys
OUT=Path('results/affine')
TAGS=('e5m','base','para','en2','en1','mini','bge')
CODECS={'fp32':1536,'fp16':768,'balanced16':768,'int8':388,'balanced8':388,'extra':770,'replace':768}
ESTIMATORS=('unchanged','gain','unit','mean','oracle','rewrite')
def write(name,items):
 keys=list(dict.fromkeys(k for row in items for k in row))
 with (OUT.parent/f'affine_{name}.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=keys);w.writeheader();w.writerows(items)
def stats(x,root):
 return {root+'_'+k:float(v) for k,v in zip(('median','p95','max'),np.quantile(x,[.5,.95,1.],method='higher'))}
def load(path):
 with np.load(path) as a:return dict(a)
def run():
 conditions=[];edits=[];by_model=[]
 reference=None
 for tag in TAGS:
  z=load(OUT/(tag+'.npz'))
  ids=np.r_[z['bank'],z['queries']]
  if reference is None:reference=ids
  else:assert np.array_equal(ids,reference)
  assert len(ids)==len(set(ids))==1536 and len(z['bank'])==256
  assert np.array_equal(ids,np.random.default_rng(632487).permutation(np.sort(ids)))
  assert not np.any(z['duplicate']&~z['canonical'])
  assert z['check_max']<5.e-5
  g=z['gain'];b=z['bias'];w=np.reciprocal(g);B=float(w@b)
  assert np.isclose(B,z['B'],rtol=0.,atol=1.e-12)
  assert np.isclose(np.linalg.norm(w),z['weight_norm'])
  r=z['radius'][256:];d=z['dispersion'];n=len(r)
  assert np.all(r>0) and np.all(d>=0) and np.all(d<=1.0001)
  info=dict(model=tag,B=B,min_gamma=abs(g).min(),n=n,training=len(z['bank']),duplicate=int(z['duplicate'].sum()),canonical=int(z['canonical'].sum()),check_max=float(z['check_max']),**stats(r,'norm'),**stats(d,'dispersion'))
  if B:
   info.update(**stats(np.linalg.norm(w)*r/abs(B),'condition'))
  by_model.append(info)
  for c,size in CODECS.items():
   key=c+'_';allowed=B!=0 or c in ('extra','replace')
   assert allowed==(key+'h' in z)
   assert int(z[key+'bytes'])==size
   e=z[key+'projection_error']
   err=z[key+'original_error']
   assert np.all(np.isfinite(e)) and np.all(err>=0)
   if c=='fp32':assert np.all(e==0) and np.all(err==0)
   if c=='extra':
    assert np.array_equal(e,z['fp16_projection_error'])
    assert np.array_equal(err,z['fp16_original_error'])
   record=dict(model=tag,codec=c,bytes=size,n=n,**stats(abs(e),'dot'),**stats(err,'input'))
   if c.startswith('balanced'):
    bound=z[key+'bound']
    assert np.all(abs(e)<=bound+1.e-10*np.maximum(1.,np.linalg.norm(w)*err))
    record.update(**stats(bound,'bound'),**stats(z[key+'changed'],'changes'))
   if allowed:
    h=z[key+'h'];spread=z[key+'spread_estimate']
    assert h.shape==r.shape==spread.shape==(1280,)
    if c in ('extra','replace'):
     assert np.array_equal(h,1./r.astype('f2').astype('d'))
    else:
     assert np.allclose(B*h,z['exact_projection']+e,atol=1.e-10*np.maximum(1.,np.linalg.norm(w)*err),rtol=1.e-9)
    with np.errstate(divide='ignore',invalid='ignore'):
     ratio_err=np.abs(1./(r*h)-1.)
    de=abs(spread-d)
    record.update(reversed=int((h<=0).sum()),undefined=int((h==0).sum()),spread_invalid=int((~np.isfinite(spread)|(spread<0)|(spread>1.)).sum()),
                  **stats(ratio_err,'radius_rel'),**stats(np.where(np.isfinite(de),de,np.inf),'dispersion_abs'))
   conditions.append(record)
   for target in ('strip','donor'):
    orig=z[target+'_reference'];assert orig.shape==(1280,) and np.all((orig>=0)&(orig<256))
    values=z[key+target+'_error'];neighbors=z[key+target+'_neighbor']
    names=ESTIMATORS if allowed else ESTIMATORS[:-1]
    assert values.shape==neighbors.shape==(len(names),1280)
    assert np.all((neighbors>=0)&(neighbors<256)) and np.all((values>=0)&(values<2.00001))
    if c in ['fp16','extra']:
     assert np.array_equal(values[:5],z['fp16_'+target+'_error'][:5])
     assert np.array_equal(neighbors[:5],z['fp16_'+target+'_neighbor'][:5])
    for m,error,a in zip(names,values,neighbors):
     eq=a==orig
     clean=~z['canonical']
     edits.append(dict(model=tag,codec=c,bytes=size,target=target,method=m,n=len(eq),matches=int(eq.sum()),fresh_n=int(clean.sum()),fresh_matches=int((eq&clean).sum()),**stats(error,'l2'),mean_cosine=float(1.-.5*(error.astype('d')**2).mean())))
  print(tag,'checked',B,flush=True)
 assert len(conditions)==49 and len(edits)==sum(2*(5+int('reversed' in z)) for z in conditions)
 write('models',by_model);write('codes',conditions);write('edits',edits)
 print('Checked',len(conditions),'code comparisons and',len(edits),'edits on',sum(r['n'] for r in edits),'row decisions.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
