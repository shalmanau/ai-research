"""Independent recount of the corrected and measured-target scalar trials."""
from pathlib import Path
import numpy as np
import csv
MAIN=Path('results/affine');OUT=Path('results/affine_adjust')
def get(p):
 with np.load(p) as z:return dict(z)
def stats(x,key):
 return {key+'_'+k:float(v) for k,v in zip(('median','p95','max'),np.quantile(x,[.5,.95,1.],method='higher'))}
def rel(h,r):
 with np.errstate(divide='ignore',invalid='ignore'):
  return abs(1./(r*h)-1.)
def run():
 rows=[];names=['nearest','measured','measured_pair','actual','actual_single','actual_pair']
 for tag in ('e5m','base','para','en2','en1','mini','bge'):
  z=get(MAIN/(tag+'.npz'));a=get(OUT/(tag+'.npz'))
  for k in ('queries','bank','source_sha','B'):assert np.array_equal(a[k],z[k])
  B=float(a['B'])
  if B==0:
   assert tag=='base' and len(a)==4
   continue
  r=z['radius'][256:];ref=rel(z['fp32_h'],r);n=len(r)
  for k,size in [('fp16',768),('int8',388),('fp32',1536)]:
   for m in names:
    if k=='fp32' and m.startswith('measured'):continue
    key=k+'_'+m+'_';h=a[key+'h'];delta=a[key+'projection_error']
    assert np.isfinite(h).all()
    residual=B*h-B/r
    assert np.array_equal(residual,a[key+'residual'])
    assert np.allclose(B*h,z['exact_projection']+delta,atol=2.e-10*np.maximum(1.,a[key+'dist']*z['weight_norm']))
    error=rel(h,r)
    trial=dict(model=tag,format=k,method=m,bytes=size,n=n,reversed=int((h<=0).sum()),better_than_fp32=int((error<ref).sum()),**stats(error,'radius_rel'),**stats(a[key+'dist'],'input_l2'),**stats(a[key+'changed'],'changes'))
    prev={('fp16','nearest'):'fp16',('fp16','measured'):'balanced16',('int8','nearest'):'int8',('int8','measured'):'balanced8'}.get((k,m))
    if prev:assert np.allclose(h,z[prev+'_h'])
    for edit in ['strip','donor']:
     pred=a[key+edit+'_neighbor'];d=a[key+edit+'_error']
     assert len(pred)==len(d)==1280 and np.all((pred>=0)&(pred<256))
     assert np.all(np.isfinite(d)&(d>=0)&(d<2.00001))
     if prev:assert np.array_equal(pred,z[prev+'_'+edit+'_neighbor'][-1])
     trial[edit+'_matches']=int((pred==z[edit+'_reference']).sum())
     trial.update(**stats(d,edit+'_l2'))
    if m!='nearest':
     base=k+'_'+m.split('_')[0]+'_'
     bound=a[base+'bound'];exc=a[base+'excess']
     assert np.all((exc>=0)&(bound>=exc))
     roundoff=2.e-10*np.maximum(1.,a[key+'dist']*z['weight_norm'])
     e=abs(residual) if m.startswith('actual') else abs(delta)
     assert np.all(e<=bound+roundoff),(tag,k,m,np.max(e-bound-roundoff))
     trial.update(outside=int((exc>0).sum()),**stats(bound,'bound'))
     if '_' in m:
      e0=abs(a[base+('residual' if m.startswith('actual') else 'projection_error')])
      assert np.all(e<=e0+roundoff)
      steps=a[key+'steps'];assert steps.shape==(n,3) and np.all(steps<=(1 if m.endswith('single') else 2))
      trial.update(any_step=int((steps.max(1)>0).sum()),**stats(steps.sum(1),'flips'))
    rows.append(trial)
  print(tag,'checked',flush=True)
 assert len(rows)==96
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT.parent/'affine_adjust.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
 print('Checked 96 settings,',sum(r['n'] for r in rows),'length diagnostics and',2*sum(r['n'] for r in rows),'nearest IDs.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
