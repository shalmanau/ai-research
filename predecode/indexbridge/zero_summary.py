"""Fixed comparisons and paired uncertainty over original unique query rows."""
import json,sys
import numpy as np
from zero_run import ROOT,TASKS,emit_csv
from pathlib import Path
KEYS=('ndcg','recall','mrr')
PAIRS={
 'gate':('updated','existing','updated_raw','updated_dense','existing_dense','bm','raw','title','raw_mix','rm3','lex_gate','lex_winner','zero_control','permuted','mean','projection','loo','rocchio','agree','anti','gate_only','neighbor_only','gate_raw','posterior+bm','prior+bm'),
 'gate_tuned':('updated_tuned','existing_tuned','bm','lex_gate_tuned','lex_winner','zero_control','agree_tuned','anti_tuned','projection_tuned','loo_tuned'),
 'zero_winner':('updated_tuned','existing_tuned','bm','lex_winner','zero_control'),
 'projection':('updated','existing','bm','lex_winner','rocchio','loo','mean','agree','lex_gate','prior+bm','posterior+bm'),
 'prior+bm':('update+bm','old+bm','raw','lex_winner','posterior+bm'),
 'agree':('updated','existing','bm','lex_winner','lex_agree','mean','projection'),
 'mean':('updated','existing','bm','lex_mean','lex_winner'),
 'anti':('updated','existing','bm','lex_anti','lex_winner','agree'),
 'loo':('updated','existing','bm','lex_winner','prior+bm'),
 'lex_winner':('updated_tuned','existing_tuned','bm'),
 'lex_gate':('updated','existing','bm')}
def methods(path):
 with np.load(path,allow_pickle=False) as z:
  return {str(k):a.astype('d') for k,a in zip(z['names'],z['scores'])},json.loads(str(z['metadata']))
def read_original(task,old,limit):
 items={}
 base=Path('results')/f'n{limit}'
 for view in ('all','u10a','u10b','u10c'):
  file=base/f'{task}_{old}_{view}.npz'
  if not file.exists():continue
  with np.load(file,allow_pickle=False) as z:
   for name,m in zip(z['names'],z['metrics']):items.setdefault(str(name),[]).append(m.astype('d'))
 return {k:np.mean(v,axis=0) for k,v in items.items() if k in ('prior+bm','posterior+bm','old+bm','update+bm','bm25')}
def collect():
 rows=[];cost=[];pairs=[];diag=[]
 for limit in (256,64):
  for task in TASKS:
   for old in ('mini','e5'):
    file=ROOT/f'{task}_{old}_{limit}.npz'
    if not file.exists():continue
    scores,meta=methods(file)
    raw=read_original(task,old,limit)
    scores.update(raw)
    cost.append(meta)
    info=dict(limit=limit,task=task,old=old)
    n=meta['test']
    miss=scores['raw'][0]==0
    for name,m in scores.items():
     row=dict(**info,method=name,n=n)
     row.update(dict(zip(KEYS,m.mean(1))))
     rows.append(row)
     for idx,which in ((miss,'bm25_miss'),(~miss,'bm25_hit')):
      diag.append(dict(**info,method=name,subset=which,n=int(idx.sum()),ndcg=m[0,idx].mean(),recall=m[1,idx].mean(),
                       found=int((m[0,idx]>0).sum()),first=int((m[2,idx]==1).sum())))
    rng=np.random.default_rng(814907+(task=='nfcorpus'))
    weight=np.stack([np.bincount(draw,minlength=n) for draw in rng.integers(0,n,(2000,n))])/n
    for a,controls in PAIRS.items():
     for b in controls:
      if b not in scores:continue
      diff=scores[a]-scores[b]
      boots=diff@weight.T
      win=(diff[0]>0).sum();loss=(diff[0]<0).sum()
      row=dict(**info,a=a,b=b,n=n,wins=win,ties=n-win-loss,losses=loss)
      for name,d,bts in zip(KEYS,diff,boots):
       lo,hi=np.quantile(bts,[.025,.975])
       row[name]=d.mean()
       row[name+'_lo']=lo
       row[name+'_hi']=hi
      pairs.append(row)
 for file,what in [('summary',rows),('cost',cost),('pairs',pairs),('subset',diag)]:
  assert what; emit_csv(ROOT/(file+'.csv'),what)
 print('evaluations',len(rows),'paired',len(pairs))
if __name__=='__main__':collect()
