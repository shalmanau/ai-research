"""Fresh retrieval strata. Repeated anchor draws on the same query are correlated."""
import sys,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from dataset import canon
from judge import PART,load_corpus
from summary import save
KEYS={'bm25','bm25_title','prior','prior+bm','update','old','update+bm','update+tuned','old+bm','rocchio+bm',
      'posterior','posterior+bm','posterior+tuned','sum','sum+bm','sum+tuned','shuffled','shuffled+bm','ridge_score','ridge_score+bm','tmc_posterior','tmc_posterior+bm'}
def extract(p):
 with np.load(p) as z:
  return {name:m[0] for name,m in zip(z['names'],z['metrics']) if name in KEYS}
def run(limit,tasks):
 folder=Path('results')/f'n{limit}';rows=[];summary=[]
 for task in tasks:
  data,bank=load_corpus(task,limit)
  q=data['qrels'][PART:];n=len(q)
  dx=[canon(x) for x in data['docs']];titles=[canon(x) for x in data['titles']]
  loc={k:i for i,k in enumerate(data['doc_ids'])}
  tr={loc[k] for a in data['qrels'][:PART] for k in a}
  docs_seen={dx[i] for i in tr}
  counts=Counter(dx)
  matched=[set(loc[k] for k in a) for a in q]
  texts=[set(dx[i] for i in a) for a in matched]
  overlaps=np.array([bool(t&docs_seen) for t in texts])
  repeated=np.array([any(counts[t]>1 for t in row) for row in texts])
  copies=np.array([canon(text) in {titles[i] for i in a} for text,a in zip(data['queries'][PART:],matched)])
  for old in ('mini','e5'):
   other='e5' if old=='mini' else 'mini'
   base=folder/(task+'_'+old+'_all.npz')
   if not base.exists():continue
   reference=extract(base)
   for view in ('u10a','u10b','u10c','fps10','u02','u20'):
    p=folder/f'{task}_{old}_{view}.npz'
    if not p.exists():continue
    scores=reference|extract(p)
    with np.load(p) as z:paid=set(z['anchors'].tolist())
    purchase={dx[i] for i in paid}
    hit=np.array([bool(x&paid) for x in matched])
    equivalent=np.array([bool(x&purchase) for x in texts])
    untouched=(~equivalent)&(~overlaps)&(~copies)&(~repeated)
    status=dict(task=task,old=old,view=view)
    summary.append(dict(**status,queries=n,paid=int(hit.sum()),equivalent=int(equivalent.sum()),train_docs=int(overlaps.sum()),
                        repeated=int(repeated.sum()),copy_of_title=int(copies.sum()),strict=int(untouched.sum())))
    for sub,mask in [('unpaid',~equivalent),('paid',equivalent),('strict',untouched)]:
     if not mask.sum():continue
     for name,v in sorted(scores.items()):
      rows.append(dict(**status,stratum=sub,queries=mask.sum(),method=name,ndcg=v[mask].mean(dtype='d')))
 save(folder/'coverage.csv',summary);save(folder/'strata.csv',rows)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2:] or ['scifact','nfcorpus'])
