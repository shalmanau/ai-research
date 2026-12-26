"""Aggregate by query, never treating repeats on different document samples as extra people."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import csv,sys,json
def save(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
COMPARE={
 'posterior':('update','old','bm25','prior','ridge_score','sum','shuffled','rocchio','ridge_query','procrustes','procrustes_centered','neighbor','tmc_posterior'),
 'posterior+bm':('update+bm','update','old+bm','bm25','bm25_title','prior+bm','ridge_score+bm','sum+bm','shuffled+bm',
                 'rocchio+bm','ridge_query+bm','procrustes+bm','procrustes_centered+bm','neighbor+bm','tmc_posterior+bm'),
 'posterior+tuned':('update+tuned','old+tuned','prior+tuned','rocchio+tuned','sum+tuned','ridge_score+tuned','ridge_query+tuned','bm25'),
 'posterior+rrf':('update+rrf','old+rrf','prior+rrf','rocchio+rrf','sum+rrf','ridge_score+rrf','ridge_query+rrf'),
 'tmc_posterior+bm':('update+bm','posterior+bm','tmc_ridge+bm','bm25')}
def collect(folder,task,old):
 tag=task+'_'+old+'_'
 rows=[]
 for p in sorted(folder.glob(tag+'*.npz')):
  view=p.stem[len(tag):]
  if view.startswith(('era_','hv_')):view=view.split('_')[-1]
  with np.load(p,allow_pickle=False) as z:
   for m,k in zip(z['metrics'],z['names']):
    rows.append((view,str(k),m.astype('d')))
 return rows
def aggregate(folder,task,old):
 rows=collect(folder,task,old)
 if not rows:return [],[],[]
 known={'all','u10a','u10b','u10c','u02','u20','fps10'}
 records={(v,k):m for v,k,m in rows}
 assert len(records)==len(rows) and all(v in known for v,k in records)
 n=len(rows[0][2][0])
 rng=np.random.default_rng(814907+(task=='nfcorpus'))
 draw=rng.integers(0,n,(2000,n))
 weight=np.vstack([np.bincount(a,minlength=n) for a in draw])/n
 summary=[];comparison=[];extra=[]
 for group,views in [('u10',['u10a','u10b','u10c']),('u02',['u02']),('u20',['u20']),('fps10',['fps10']),('first',['u10a'])]:
  if not all(any(v==view for v,k in records) for view in views):continue
  options=sorted({k for v,k in records if v=='all' or v in views})
  merged={};setting=dict(task=task,old=old,group=group)
  for k in options:
   if ('all',k) in records:x=np.stack([records['all',k]])
   elif all((view,k) in records for view in views):x=np.stack([records[view,k] for view in views])
   else:continue
   obs=x.mean(0);merged[k]=obs
   if ('all',k) not in records or group in ('u10','first'):
    summary.append(dict(**setting,method=k,repeats=len(x),queries=n,ndcg=obs[0].mean(),recall=obs[1].mean(),mrr=obs[2].mean(),
                        seed_ndcg_min=x[:,0].mean(1).min(),seed_ndcg_max=x[:,0].mean(1).max()))
  linked=[(a,b) for a,items in COMPARE.items() for b in items]
  for neural in ('era','hv'):
   for name in ('','+bm','+tuned','+rrf'):
    linked.append(('posterior'+name,neural+name))
  pairs=[p for p in linked if p[0] in merged and p[1] in merged]
  if not pairs:continue
  deltas=np.stack([merged[a]-merged[b] for a,b in pairs],axis=0)
  mean=deltas.mean(axis=-1)
  samples=weight@deltas[:,0].T
  ci=np.quantile(samples,[.025,.975],axis=0)
  for i,(a,b) in enumerate(pairs):
   wins=np.count_nonzero(deltas[i,0]>1.e-7);losses=np.count_nonzero(deltas[i,0]<-1.e-7)
   comparison.append(dict(**setting,method=a,reference=b,queries=n,delta_ndcg=mean[i,0],lo=ci[0,i],hi=ci[1,i],
                          delta_recall=mean[i,1],delta_mrr=mean[i,2],wins=wins,tied=n-wins-losses,losses=losses,
                          within_margin=int(ci[0,i]>-.01),positive=int(ci[0,i]>0)))
  if group=='u10':
   for k in ('posterior','posterior+bm','posterior+tuned'):
    base={'posterior':'update','posterior+bm':'update+bm','posterior+tuned':'update+tuned'}[k]
    control={'posterior':'sum','posterior+bm':'sum+bm','posterior+tuned':'sum+tuned'}[k]
    if not all(x in merged for x in (k,base,control)):continue
    print(task,old,k,'%.5f vs %s %.5f / %s %.5f / BM25 %.5f'%(merged[k][0].mean(),base,merged[base][0].mean(),control,merged[control][0].mean(),merged['bm25'][0].mean()),flush=True)
   for k in ('posterior+bm','update+bm','old+bm','bm25','prior+bm','sum+bm'):
    if k not in merged:continue
    for i,score in enumerate(merged[k][0]):extra.append(dict(task=task,old=old,method=k,query_row=i,ndcg=score))
 return summary,comparison,extra
def run(limit):
 folder=Path('results')/f'n{limit}'
 records=[[],[],[]]
 for task in ('scifact','nfcorpus'):
  for old in ('mini','e5'):
   r=aggregate(folder,task,old)
   for pairs,item in zip(records,r):pairs.extend(item)
 for key,r in zip(('summary','paired','query'),records):save(folder/(key+'.csv'),r)
if __name__=='__main__':run(int(sys.argv[1]))
