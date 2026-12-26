"""Recompute all edge-case quantization diagnostics and compare original studies."""
from pathlib import Path
import numpy as np
import csv
DIR=Path('results')
def load(p):
 with np.load(DIR/(p+'.npz'),allow_pickle=False) as z:return dict(z)
def quantile(x):
 return [np.sort(x)[int(np.ceil(t*(len(x)-1)))] for t in (.5,.95,1.)]
def check(m):
 z=load('affine_edge/'+m)
 orig=load('affine/'+m if m!='mini6' else 'affine_external/en')
 assert z['source_sha']==orig['source_sha']
 assert np.array_equal(z['gain'],orig['gain']) and np.array_equal(z['bias'],orig['bias'])
 g=z['gain'];b=z['bias'];B=float((1./g)@b)
 style=('strip',) if m=='mini6' else ('strip','donor')
 n=len(z['radius'])-256
 assert n==(2718 if m=='mini6' else 1280)
 assert len(set(z['ids']))==n+256 and np.array_equal(z['radius'][256:],orig['radius'][-n:])
 for key in style:
  expected=orig['neighbors' if m=='mini6' else key+'_reference']
  assert np.array_equal(expected,z[key+'_reference'])
 for code in sorted(k[:-2] for k in z if k.endswith('_C')):
  fmt,name=code.split('_',1)
  q=lambda k:z[code+'_'+k]
  nbytes=2*len(g) if fmt=='fp16' else len(g)+4
  assert nbytes==int(q('bytes'))
  c=float(q('C'))
  if name=='fixed':
   s=abs(g)/np.median(abs(g));changed=np.sum(s<2.**-12)
   expected=B if B else np.sqrt(len(g))*(2.**-10 if fmt=='fp16' else 1./127.)/2.
   assert c==expected and q('scaled')==changed
   if m!='mini6' and B!=0 and not changed:
    prior=load('affine_adjust/'+m);prefix=fmt+'_actual_pair_'
    assert np.allclose(q('h')[256:],prior[prefix+'h'],atol=1.e-10,rtol=1.e-10)
    for k in style:assert np.array_equal(q(k+'_neighbor'),prior[prefix+k+'_neighbor'])
  a=q('h');r=z['radius']
  assert np.isfinite(a).all() and (r>0).all()
  with np.errstate(divide='ignore'):
   radius=abs(1./(a*r)-1.)
  row=dict(model=m,fmt=fmt,case=name,bytes=nbytes,n=n,scaled=int(q('scaled')),C=c,
           reversed=int(np.sum(a[256:]<=0)),zero=int(np.sum(a[256:]==0)),
           outside='',total=n+256)
  def stats(k,x):
   for j,v in zip(('median','p95','max'),quantile(x)):row[k+'_'+j]=float(v)
  if code+'_bound' in z:
   assert np.all(np.isfinite(q('bound'))) and (q('excess')>=0).all()
   assert np.all(q('remain')<=q('bound')+1.e-8*np.maximum(1.,q('bound')))
   row['outside']=int((q('excess')>0).sum())
  stats('radius',radius[256:]);stats('reciprocal',abs(a[256:]*r[256:]-1.))
  for k in ('changed','input_l2','storage_l2'):stats(k,q(k)[256:])
  for k in ('raw','plain','decoded'):
   row[k]=int(np.sum(q(k+'_neighbor')==z['old_reference']))
   stats(k+'_dot',q(k+'_dot'))
  for k in style:
   stats(k+'_l2',q(k+'_l2'))
   for bank in ('neighbor','both'):
    est=q(k+'_'+bank)
    assert est.shape==(n,) and min(est)>=0 and max(est)<256
    row[k+'_'+bank]=int(np.sum(est==z[k+'_reference']))
  yield row
def run():
 rows=[]
 for m in ['e5m','base','para','en2','en1','mini','bge','mini6']:
  for r in check(m):
   print(r['model'],r['fmt'],r['case'],'outside',r['outside'],'median',r['radius_median'],'raw',r['raw'],'strip',r['strip_neighbor'],r['strip_both'],flush=True)
   rows.append(r)
 with (DIR/'affine_edge.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print('Checked',len(rows),'groups and',sum(r['n'] for r in rows),'radius estimates.')
if __name__=='__main__':run()
