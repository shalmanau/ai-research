"""Independent recount of direct, mixed, and order-repaired semantic scores."""
from pathlib import Path
import numpy as np
import csv,gzip,hashlib,json,re
from scipy.stats import rankdata,spearmanr
from similarity_inputs import read,NAMES
from collections import defaultdict
OUT=Path('results/compact_similarity')
MAP=Path('results/channel_perturb')
EDITS=('full','skip','odd0','plane10','plane100','orth0','orth1','orth2','orth3','project','project_bias','bias','random_bias','odd_plane','odd_svd','teacher')
CONDITIONS=('direct','mixed')+tuple(f'{method}_{i}' for method in ('moment3','joint') for i in range(4))
def write(name,items):
 with (OUT.parent/f'compact_similarity_{name}.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=items[0]);w.writeheader();w.writerows(items)
def canon(s):return ' '.join(re.findall(r'\w+',s.lower()))
def load(path):
 with np.load(path) as a:return dict(a)
def center(X):
 A=X-X.mean(axis=-1,keepdims=True)
 B=np.linalg.norm(A,axis=-1,keepdims=True)
 assert np.all(B>0.)
 return A/B
def agreement(X,y):
 return (center(X)*center(y)).sum(axis=-1)
def ci(rankings,y):
 rng=np.random.default_rng(919163)
 names=['full','skip','project','teacher','odd0','odd_svd','plane100']
 records=[]
 for cond in ('direct','mixed'):
  values=np.array([rankings[e+'_'+cond] for e in names])
  bins=[]
  # Reset for each condition to pair the same bootstrap draws.
  rng=np.random.default_rng(919163)
  for _ in range(100):
   ids=rng.integers(len(y),size=(20,len(y)))
   ref=rankdata(y[ids],axis=-1)
   scores=agreement(rankdata(values[:,ids],axis=-1),ref)
   bins.append(scores-scores[0])
  draws=np.hstack(bins)
  assert draws.shape==(len(names),2000)
  point=agreement(rankdata(values,axis=-1),rankdata(y))
  for j,e in enumerate(names):
   low,high=np.quantile(draws[j],[.025,.975])
   records.append(dict(language='sts-b',condition=cond,edit=e,delta=point[j]-point[0],low=low,high=high,trials=draws.shape[1],seed=919163))
 write('bootstrap',records)
def main():
 data=read();meta=json.loads((OUT/'inputs.json').read_text())
 assert len(data)==12 and meta['edits']==list(EDITS)
 sentences=list(dict.fromkeys(s for k in NAMES for r in data[k] for s in (r['sentence1'],r['sentence2'])))
 assert meta['sentences']==len(sentences) and meta['sha']==hashlib.sha256(json.dumps(sentences).encode()).hexdigest()
 assert meta['pairs']==sum(map(len,data.values()))==6725 and meta['longest']<=512
 train={int(q['id']):canon(q['text']) for q in map(json.loads,gzip.open('data/massive-en-train.json.gz','rt'))}
 calls=load(MAP/'cal_full.npz')['ids']
 assert len(calls)==len(set(calls))==1536
 seen={train[k] for k in calls}
 exact={}
 for e in EDITS:
  for i in range(4):
   q=load(MAP/f'map_{e}_{i}.npz')
   for m in ('moment3','joint'):
    quality=int((q['permutation'][q['map_'+m]]==np.arange(384)).sum())
    exact[e,f'{m}_{i}']=quality
 pairs=set();records=[];audit=[];summary=[];grouped=defaultdict(list)
 for k in NAMES:
  rows=data[k]
  truth=np.array([float(r['score']) for r in rows])
  X=load(OUT/(k+'.npz'))
  assert len(X)==160 and np.array_equal(X['full_direct'],X['full_mixed'])
  keep=[];overlap=duplicate=0
  for r in rows:
   key=tuple(sorted((canon(r['sentence1']),canon(r['sentence2']))))
   repeated=key in pairs;known=bool(seen.intersection(key))
   keep.append(not (repeated or known));pairs.add(key)
   overlap+=known;duplicate+=repeated
  audit.append(dict(language=k,n=len(rows),overlaps=overlap,repeats=duplicate,kept=sum(keep),tied_gold=len(rows)-len(set(truth))))
  for label,mask in [('all',np.ones(len(rows),'?')),('fresh',np.array(keep))]:
   if mask.sum()<3:continue
   y=truth[mask]
   values=np.vstack([X[e+'_'+m][mask] for e in EDITS for m in CONDITIONS])
   assert values.shape==(160,len(y)) and np.isfinite(values).all() and np.max(abs(values))<=1.00001
   rank=agreement(rankdata(values,axis=-1),rankdata(y))
   direct=agreement(values,y)
   assert np.allclose(rank[0],spearmanr(y,values[0]).statistic,atol=1.e-10)
   for i,e in enumerate(EDITS):
    for j,m in enumerate(CONDITIONS):
     a=i*len(CONDITIONS)+j
     hits=exact.get((e,m),384)
     if hits==384 and j>=2:assert np.array_equal(X[e+'_'+m],X[e+'_mixed'])
     item=dict(language=k,subset=label,n=len(y),edit=e,condition=m,hits=hits,spearman=rank[a],pearson=direct[a],output_ties=len(y)-len(np.unique(values[a])))
     records.append(item)
     group='sts-b' if k=='sts-b' else 'sts17'
     grouped[group,label,e,m].append(item)
  if k=='sts-b':ci(X,truth)
  print(k,len(rows),sum(keep),flush=True)
 for (g,label,e,m),pool in grouped.items():
  if label=='all':assert len(pool)==(1 if g=='sts-b' else 11)
  item=dict(dataset=g,subset=label,edit=e,condition=m,files=len(pool),pairs=sum(r['n'] for r in pool),
            hits=pool[0]['hits'],spearman=np.mean([r['spearman'] for r in pool]),pearson=np.mean([r['pearson'] for r in pool]))
  summary.append(item)
  if label=='all' and m in ('direct','mixed'):print(g,e,m,round(item['spearman'],6))
 assert len([r for r in records if r['subset']=='all'])==1920
 write('rows',records);write('summary',summary);write('audit',audit)
 print('Checked 6725 pairs in 12 input files, 160 variants and 2000 paired bootstrap draws.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 main()
