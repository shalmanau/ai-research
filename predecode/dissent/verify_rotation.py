"""Recount Householder, direct scalar and raw storage controls."""
from pathlib import Path
import numpy as np
import csv
MAIN=Path('results/affine')
OUT=Path('results/affine_rotation')
def data(p):
 with np.load(p) as z:return dict(z)
def stats(x,key):
 return {key+'_'+k:float(v) for k,v in zip(('median','p95','max'),np.quantile(x,[.5,.95,1.],method='higher'))}
def run():
 rows=[]
 for t in ('e5m','base','para','en2','en1','mini','bge'):
  z=data(MAIN/(t+'.npz'));a=data(OUT/(t+'.npz'))
  for k in ('queries','bank','source_sha'):assert np.array_equal(a[k],z[k])
  w=1./z['gain'];r=z['radius'][256:]
  c=(-1 if w[0]>0 else 1)*z['B']/np.linalg.norm(w)
  assert np.isclose(c,a['c'],rtol=1.e-10,atol=0.)
  ss=a['shift'];scale=max(abs(c),np.sqrt(np.square(z['bias']).sum()+np.square(z['gain']).sum())/1024)
  assert np.isclose(abs(ss),scale)
  effect=abs(ss**2-c**2)/r/z['radius'][:256].min()
  assert np.allclose(effect,a['shift_effect'],atol=1.e-14)
  for m in ['fp16','balanced16','random','rotation','shifted','replace','raw','pre']:
   name=m+'_'
   yes=a[name+'original']==a['original']
   assert np.all((a[name+'original']>=0)&(a[name+'original']<256)) and len(yes)==1280
   assert np.all(a[name+'mad']<=a[name+'maxdot']) and np.all(a[name+'mad']>=0.)
   record=dict(model=t,method=m,bytes=768,n=len(yes),c=float(c),shift=float(ss),shift_bound=float(effect.max()),original=int(yes.sum()),dot_error=float(a[name+'mad'].mean()),dot_max=float(a[name+'maxdot'].max()))
   if name+'inverse' not in a:
    assert not c and m in ('fp16','balanced16','random','rotation')
   else:
    h=a[name+'inverse']
    with np.errstate(divide='ignore',invalid='ignore'):
     error=abs(1./(r*h)-1.)
    record.update(reversed=int((h<=0).sum()),zero=int((h==0).sum()),**stats(error,'radius_rel'))
    for edit in ['strip','donor']:
     pred=a[name+edit+'_neighbor'];d=a[name+edit+'_error']
     assert pred.shape==d.shape==(1280,) and np.all((pred>=0)&(pred<256))
     assert np.all(np.isfinite(d)&(d>=0)&(d<2.00001))
     if m in ('fp16','balanced16','replace'):
      assert np.array_equal(pred,z[name+edit+'_neighbor'][-1])
      assert np.allclose(d,z[name+edit+'_error'][-1],atol=1.e-10)
     record[edit+'_matches']=int((pred==z[edit+'_reference']).sum())
     record.update(**stats(d,edit+'_l2'))
   rows.append(record)
 assert len(rows)==56
 with (OUT.parent/'affine_rotation.csv').open('w') as stream:
  fields=list(dict.fromkeys(k for r in rows for k in r))
  w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
 print('Checked 56 equal-byte methods across seven checkpoints and',sum(r['n']*(1+2*int('zero' in r)) for r in rows),'neighbor predictions.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
