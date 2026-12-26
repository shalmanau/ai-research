"""Recombine saved machine-level predictions. Reports cluster uncertainty for new-query classification only."""
import os
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,sys
def records(task):
 root=Path('results')/task;out=[]
 for p in sorted(root.glob('*.json')):
  out.extend(json.loads(p.read_text()))
 return out
def dump(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with open('results/'+name+'.csv','w') as f:
  c=csv.DictWriter(f,fieldnames=keys);c.writeheader();c.writerows(rows)
def summary():
 blind=records('blind')
 langs=sorted(set(a['language'] for a in blind))
 rows=[]
 for l in langs:
  z={'language':l}
  for r in (1.,.8):
   kk=[a for a in blind if a['language']==l and a['overlap']==r and a['method']=='propagate']
   if not kk:continue
   z[f'score_{r}']=np.mean([k['score'] for k in kk]);z[f'n_{r}']=sum(k['n'] for k in kk)
   z[f'left_{r}']=sum(k['left'] for k in kk);z[f'right_{r}']=sum(k['right'] for k in kk)
   z[f'worst_{r}']=min(k['score'] for k in kk);z[f'best_{r}']=max(k['score'] for k in kk)
  rows.append(z)
 dump('all_blind',blind);dump('blind',rows)
 for k in ('score_1.0','score_0.8'):
  if all(k in r for r in rows):
   print(k,'macro',round(np.mean([r[k] for r in rows]),4),' '.join(f"{r['language']}={r[k]:.3f}" for r in rows))
 comp=[r for r in blind if r['overlap']==1 and r['cohort']==0]+records('gw')
 if comp:
  mat=[]
  for l in langs:mat.append({'language':l,**{r['method']:r['score'] for r in comp if r['language']==l}})
  dump('comparators',mat)
  for m in set(r['method'] for r in comp):
   v=[r['score'] for r in comp if r['method']==m]
   print(m,len(v),round(np.mean(v),4))
 app=records('app')
 if app:
  dump('all_app',app)
  for task in ('massive','intents'):
   for r in (1.,.8):
    data=[a for a in app if a['task']==task and a['overlap']==r]
    if not data:continue
    matrix=[]
    for l in langs:
     subset=[a for a in data if a['language']==l]
     if subset: matrix.append({'language':l,'n':subset[0]['n'],**{a['method']:a['score'] for a in subset}})
    dump(f'app_{task}_{r}',matrix)
    print(task,r,len(matrix),{k:round(np.mean([a[k] for a in matrix]),4) for k in matrix[0] if k!='language'})
def bootstrap():
 # New-query accuracy only, fixed trained classifiers, shared-ID bootstrap.
 root=Path('results/app');out=[]
 for r in (1.,.8):
  for task in ('massive','intents'):
   draws={};totals={}
   for f in root.glob('*_'+str(r)+'.npz'):
    with np.load(f) as z:
     T=z[task+'_truth'];U=z['test'];cols=['propagate','lexical','seed_opt','oracle']
     C=np.stack([z[task+'_'+k]==T for k in cols]).astype('int32').T
     for i,v in zip(U,C):
      draws[i]=draws.get(i,0)+v;totals[i]=totals.get(i,0)+1
   x=np.array([draws[i] for i in sorted(draws)])
   n=np.array([totals[i] for i in sorted(draws)])
   if n.size==0:continue
   rng=np.random.default_rng(5151)
   values=[]
   for j in range(32):
    v=rng.integers(len(n),size=(64,len(n)))
    values.append(x[v].sum(1)/n[v].sum(1)[:,None])
   z=np.concatenate(values)
   for i in range(1,len(cols)):
    d=z[:,0]-z[:,i]
    a,b=np.quantile(d,[.025,.975])
    out.append(dict(overlap=r,task=task,control=cols[i],n=int(n.sum()),unique_ids=len(n),pooled_delta=float((x[:,0]-x[:,i]).sum()/n.sum()),low=a,high=b))
 dump('new_query_ci',out)
if __name__=='__main__':summary();bootstrap()
