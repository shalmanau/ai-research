"""Recount all energy methods, check numerical bounds and prescribed storage."""
from pathlib import Path
import numpy as np
import csv
D=Path('results')
MODELS=('e5m','base','para','en2','en1','mini','bge')
def get(p):
 with np.load(D/(p+'.npz'),allow_pickle=False) as z:return dict(z)
def score(m):
 z=get('affine_energy/'+m);ref=get('affine/'+m);prior=get('affine_edge/'+m)
 for k in ('radius','source_sha'):assert np.array_equal(z[k],ref[k])
 assert np.array_equal(z['old'],prior['old_reference']) and np.array_equal(z['ids'],prior['ids'])
 for k in ('strip','donor'):assert np.array_equal(z[k],ref[k+'_reference'])
 n=len(z['radius']);idx=slice(256,None)
 assert n==1536 and len(set(z['ids']))==1536
 def quantile(x):
  return np.sort(x)[np.ceil((len(x)-1)*np.array([.5,.95,1.])).astype(int)]
 for code in sorted(k[:-6] for k in z if k.endswith('_bytes')):
  q=lambda name:z[code+'_'+name]
  assert int(q('bytes'))==(768 if code.startswith('fp16') else 388)
  h=q('h');r=z['radius']
  with np.errstate(divide='ignore'):err=abs(1./(r*h)-1.)
  assert np.allclose(err,q('error'),atol=1.e-14)
  row=dict(model=m,code=code,bytes=int(q('bytes')),n=n-256,all_rows=n,scaled=int(z['scaled']),invalid=int((h<=0).sum()),
           outside='',unbracketed_rows='',unbracketed_coordinates='',capacity='',median_changes='',min_m='',max_m='',
           max_scale_ratio='',lower_bound_hits='',max_projection_bound='',equal_integer_reference='')
  def stats(k,arr):
   assert not np.isnan(arr).any()
   row[k+'_mean']=float(np.mean(arr,dtype='d'))
   for lab,v in zip(('median','p95','max'),quantile(arr)):row[k+'_'+lab]=float(v)
  if code.startswith('fp16_'):
   if not code.endswith('_near'):
    row['outside']=int((q('excess')>0).sum())
    row['max_projection_bound']=float(q('bound').max())
    row['median_changes']=int(quantile(q('changed')[idx])[0])
    assert np.all(q('remain')<=q('bound')+1.e-10)
    if code.endswith('_pair'):
     prev=z[code[:-4]+'interval_remain']
     assert np.all(q('remain')<=prev)
   if code=='fp16_raw_near' and m!='mini':
    old=get('affine_rotation/'+m)
    assert np.allclose(h[idx],old['raw_inverse'],rtol=1.e-12)
  elif code.startswith('int8_offset_'):
   assert m=='base'
   mask=q('feasible');row['outside']=int((~mask).sum())
   row['capacity']=float(q('C'));row['min_m']=int(min(q('integer')));row['max_m']=int(max(q('integer')))
   row['max_scale_ratio']=float(max(q('ratio')))
   assert np.all(err[mask]<=2.**-24/(1.-2.**-24)+1.e-13)
   key='int8_'+code.rsplit('_',1)[1]
   old=prior[key+'_h'];current=abs((old-1./r)*row['capacity'])
   assert np.all(current+1.e-12>=q('lower'))
   row['lower_bound_hits']=int((abs(current-q('lower'))<1.e-12).sum())
  else:
   rate=float(q('eta'))
   assert np.all(abs(q('fp32_error'))<=2.**-24)
   assert max(err)<=(1.+2.**-24)**(1/rate)-1.+1.e-11
   count=q('unbracketed')
   row['unbracketed_coordinates']=int(count.sum())
   row['unbracketed_rows']=int((count>0).sum())
   assert np.array_equal(q('decoded_old'),z['int8_unit_decoded_old'])
   row['equal_integer_reference']=True
  for k in ('error','input','angle'):stats(k,q(k)[idx])
  for k in ('raw','decoded'):
   row[k+'_old']=int((q(k+'_old')==z['old']).sum())
   row[k+'_avg']=float(q(k+'_avg').mean(dtype='d'))
   row[k+'_max']=float(q(k+'_max').max())
  for k in ('strip','donor'):
   stats(k+'_l2',q(k+'_l2'))
   for c in ('fresh','both'):
    nn=q(k+'_'+c)
    assert nn.shape==(1280,) and min(nn)>=0 and max(nn)<256
    row[k+'_'+c]=int((nn==z[k]).sum())
  yield row
def run():
 rows=[]
 for m in MODELS:
  for row in score(m):
   print(m,row['code'],row['outside'],row['error_median'],row['error_p95'],row['raw_old'],row['decoded_old'],row['donor_both'],flush=True)
   rows.append(row)
 assert len(rows)==7*12+4
 with (D/'affine_energy.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Checked',len(rows),'groups and',1280*len(rows),'query-level norms.')
if __name__=='__main__':run()
