"""Offline cross-check. Requires only Python, NumPy, ledger.html and numeric results."""
from pathlib import Path
import os,json,csv,base64,hashlib
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(path):
 with (ROOT/path).open() as f:return list(csv.DictReader(f))
def array(raw):
 return np.frombuffer(base64.b64decode(raw,validate=True),dtype='u1')
def check_close(v,expect,tol=2.e-7):
 diff=np.abs(np.asarray(v)-expect)
 assert np.isfinite(diff).all() and diff.max()<tol, (float(diff.max()),tol)
def intervals(difference,groups,seed):
 # Resample group sums directly, without the original weight-matrix implementation.
 ids,classes,sizes=np.unique(groups,return_inverse=True,return_counts=True)
 observed=np.zeros((len(ids),difference.shape[0]))
 np.add.at(observed,classes,difference.T)
 rng=np.random.default_rng(seed)
 estimates=[]
 for start in range(0,2000,50):
  chosen=rng.integers(0,len(ids),size=(50,len(ids)))
  estimates.append(observed[chosen].sum(1)/sizes[chosen].sum(1)[:,None])
 return np.quantile(np.concatenate(estimates),[.025,.975],axis=0)
def run():
 template=(ROOT/'ledger_template.html').read_text()
 a,b=template.split('@@PAYLOAD@@')
 page=(ROOT/'ledger.html').read_text()
 assert page.startswith(a) and page.endswith(b)
 record=json.loads(page[len(a):len(page)-len(b)])
 methods=record['methods'];total=0
 assert len(methods)==len(set(methods))==9
 for item in record['sets']:
  n=item['questions'];task=item['task'];part=item['part'];total+=n
  grades=array(item['grades']).reshape(len(methods),n,10).astype('d')
  counts=array(item['counts']).reshape(len(methods),n).astype('d')
  active=array(item['active']).astype('?')
  assert np.all(counts>=(grades>0).sum(2))
  assert np.all(counts<=100) and np.all(counts<=np.asarray(item['totals'])[None,:])
  d=1./np.log2(2+np.arange(10))
  ndcg=grades@d/np.asarray(item['ideal'])[None,:]
  recall=counts/np.asarray(item['totals'])[None,:]
  rr=np.max((grades>0)/np.arange(1,11),axis=-1)
  saved={}
  for tag in ('reference','systems','compress'):
   with np.load(ROOT/f'reserve/{task}_{tag}.npz',allow_pickle=False) as z:
    keep=z['strata']==part
    assert int(keep.sum())==n
    groups=z['cluster'][keep]
    for key,score in zip(z['names'],z['scores']):
     if key in methods:
      assert str(key) not in saved
      saved[str(key)]=score[:,keep].astype('d')
  for j,key in enumerate(methods):
   check_close(ndcg[j],saved[key][0])
   check_close(rr[j],saved[key][2])
   use=active if not key.endswith('_hybrid') else np.ones(n,dtype='?')
   check_close(recall[j,use],saved[key][1,use])
   assert not recall[j,~use].any()
  assert len(set(groups))==item['groups']
  delta=[]
  for key in item['limits']:
   target='e5_hybrid' if key.startswith('mini_') else 'mini_hybrid'
   delta.append(ndcg[methods.index(key)]-ndcg[methods.index(target)])
  delta=np.stack(delta)
  qlo,qhi=intervals(delta,np.arange(n),334655)
  glo,ghi=intervals(delta,groups,334656)
  actual=np.column_stack([delta.mean(axis=1),qlo,qhi,glo,ghi])
  check_close(actual,np.asarray(list(item['limits'].values())))
  j=methods.index('mini_principal_4')
  print(task,part,n,'empty',(~active).sum(),'M-4bit nDCG@10 %.4f, R@100 %.4f, MRR@10 %.4f'%(
         ndcg[j].mean(),recall[j].mean(),rr[j].mean()))
  if task=='nfcorpus' and part=='train':
   ix=list(item['limits']).index('mini_principal_4')
   print('nDCG delta against E5 hybrid, query and article-cluster 95% intervals in points',np.round(100*actual[ix],4))
 assert total==3500
 print('Verified',total*len(methods),'numeric rankings and 18 sets of paired bootstrap intervals.')
if __name__=='__main__':run()
