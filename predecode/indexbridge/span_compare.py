"""Paired uncertainty and attainable ranks for the short-context experiment."""
from pathlib import Path
import numpy as np
from summary import save
from span_score import load,ROOT
from span_inputs import POLICIES
from judge import PART,load_corpus

def tests(task,key):
 data,bank=load_corpus(task,64)
 info=load(ROOT/f'{task}_{key}_candidates.npz')
 out=load(ROOT/f'{task}_{key}_ranking.npz')
 old='mini' if key=='e5' else 'e5'
 records={str(k):v.astype('d') for k,v in zip(out['names'],out['metrics'])}
 for lim in (64,256):
  p=Path(f'results/n{lim}')/(task+'_'+old+'_all.npz')
  if not p.exists():continue
  baseline=load(p)
  for k,v in zip(baseline['names'],baseline['metrics']):
   if k in ('update+bm','update+tuned','bm25','bm25_title','old+bm','update','old'):
    records[f'{k}/{lim}']=v.astype('d')
 pairs=[]
 for policy in POLICIES:
  for k in (4,2):
   for regime in ('fixed','tuned'):
    main=f'{policy}/{k}/pack/{regime}'
    cand=[f'{policy}/{k}/{f}/{regime}' for f in ('one','random','masked','head64','head256','coverage','title','lex_best')]
    cand.append(f'{policy}/{k}/initial/fixed')
    cand.extend(f'{name}/{k}/pack/{regime}' for name in POLICIES if name!=policy)
    if k==4:cand.append(f'{policy}/2/pack/{regime}')
    cand.extend([f'{m}/{cap}' for cap in (64,256) for m in ['bm25','bm25_title','update+bm','update+tuned','old+bm','update']])
    pairs.extend((main,t) for t in cand if t in records)
 n=len(data['queries'])-PART
 seed=295661+int(task=='nfcorpus')
 rng=np.random.default_rng(seed)
 weight=np.vstack([np.bincount(sample,minlength=n) for sample in rng.integers(0,n,(2000,n))])/n
 deltas=np.stack([records[m]-records[t] for m,t in pairs])
 means=deltas.mean(axis=-1)
 ci=np.quantile(weight@deltas[:,0].T,[.025,.975],axis=0)
 rows=[];rank=[]
 for i,(main,target) in enumerate(pairs):
  wins=int(np.count_nonzero(deltas[i,0]>1.e-7));losses=int(np.count_nonzero(deltas[i,0]<-1.e-7))
  rows.append(dict(task=task,old=old,new=key,method=main,reference=target,n=n,
                   ndcg=records[main][0].mean(),other=records[target][0].mean(),delta=means[i,0],lo=ci[0,i],hi=ci[1,i],
                   delta_recall=means[i,1],delta_mrr=means[i,2],wins=wins,tied=n-wins-losses,losses=losses,
                   positive=int(ci[0,i]>0),above_margin=int(ci[0,i]>-.01)))
 where={doc:j for j,doc in enumerate(data['doc_ids'])}
 for p,policy in enumerate(POLICIES):
  for k in (2,4):
   hits=[]
   for ix,gold in enumerate(data['qrels'][PART:]):
    doc=set(info['top100'][p,PART+ix,:k])
    hits.append(sum(where[a] in doc for a in gold)/len(gold))
   baseline=records[f'{policy}/{k}/initial/fixed'][0];oracle=records[f'{policy}/{k}/oracle/fixed'][0]
   recovered=records[f'{policy}/{k}/pack/fixed'][0]
   assert np.all(oracle+1.e-6>=baseline) and np.all(oracle+1.e-6>=recovered)
   rank.append(dict(task=task,old=old,new=key,policy=policy,k=k,n=n,any_relevant=np.count_nonzero(hits),recall_k=np.mean(hits),
                    initial=baseline.mean(),best_possible=oracle.mean(),pack=recovered.mean(),
                    fraction_of_gap=(recovered-baseline).sum()/max((oracle-baseline).sum(),1.e-6)))
 return rows,rank

def run():
 pairs=[];attain=[]
 for task in ('scifact','nfcorpus'):
  for key in ('mini','e5'):
   p=ROOT/f'{task}_{key}_ranking.npz'
   if not p.exists():continue
   a,b=tests(task,key)
   pairs.extend(a);attain.extend(b)
   for r in a:
    if r['method']=='bridge/4/pack/fixed' and r['reference'] in ('update+bm/256','bridge/4/head64/fixed','bridge/4/one/fixed'):
     print(task,key,r['reference'],'%.4f delta %+.4f [%+.4f,%+.4f]'%(r['ndcg'],r['delta'],r['lo'],r['hi']),flush=True)
 save(ROOT/'paired.csv',pairs);save(ROOT/'attainable.csv',attain)
if __name__=='__main__':run()
