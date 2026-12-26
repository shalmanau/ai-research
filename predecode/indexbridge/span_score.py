"""Reorder the selected prefix only. Account for all paid candidate tokens and calibration."""
from pathlib import Path
import numpy as np
import csv,sys,math,json
from bridge import bm25,Z
from span_inputs import TOP,POLICIES,VARIANTS
from judge import load_corpus,Judgments,PART
from summary import save
ROOT=Path('spans')
WEIGHTS=(0.,.25,.5,.75,1.,1.5,2.,4.,8.)
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def reorder(stage,top,feature,k,w):
 updated=top.copy()
 order=np.argsort(-(stage[:,:k]+w*Z(feature[:,:k])),axis=1,kind='stable')
 updated[:,:k]=np.take_along_axis(top[:,:k],order,axis=1)
 return updated
def quality(g,rank):
 grades=g.G[np.arange(len(rank))[:,None],rank]
 n=(grades[:,:10]@g.dc)/g.ideal
 mrr=np.max((grades[:,:10]>0)/(1+np.arange(10)),axis=1)
 recall=(grades>0).sum(axis=1)/g.total
 return np.stack((n,recall,mrr))
def choose(g,stage,top,scores,k):
 opts=[]
 for w in WEIGHTS:
  order=reorder(stage[:PART],top[:PART],scores[:PART],k,w)
  grade=g.G[np.arange(PART)[:,None],order[:,:10]]
  val=((grade@g.dc)/g.ideal[:PART]).mean()
  opts.append((float(val),w))
 return max(opts,key=lambda x:x[0])
def one(task,key,data,bank,large,title):
 old='mini' if key=='e5' else 'e5'
 head=ROOT/f'{task}_{key}_candidates.npz'
 candidates=load(head);initial=candidates['top100'].astype('i4')
 n=len(data['docs']);q=len(data['queries'])
 g=Judgments(data['doc_ids'],data['qrels'])
 assert initial.shape==(3,q,100)
 for policy,trial,method in [(0,'all','bm25'),(1,'all','rocchio_centered+bm'),(2,'u02','posterior+bm')]:
  ref=load(Path('results/n64')/f'{task}_{old}_{trial}.npz')
  target=ref['top10'][list(ref['names']).index(method)]
  if not np.array_equal(initial[policy,PART:,:10],target):
   # Outer standardization has no real effect in exact arithmetic. Ties in FP32 may be reordered.
   mismatches=int(np.sum(initial[policy,PART:,:10]!=target))
   print('FP32 rank discrepancies',task,key,policy,mismatches,flush=True)
   if mismatches>10:raise ValueError('initial retrieval stage drift')
 variants={v:load(ROOT/f'{task}_{key}_{v}.npz') for v in VARIANTS if (ROOT/f'{task}_{key}_{v}.npz').exists()}
 assert 'pack' in variants
 query=candidates['qid'].astype('i4');doc=candidates['did'].astype('i4')
 flat=dict(head64=(candidates['head64'],candidates['length64']),
           coverage=(variants['pack']['coverage'],np.zeros(len(query),dtype=int)),
           title=(title[query,doc],np.zeros(len(query),dtype=int)))
 for name,arr in variants.items():flat[name]=(arr['scores'],arr['lengths'])
 if large:
  long=large[key]
  values=(bank[key]['queries'][query]*long['docs'][doc]).sum(1)
  flat['head256']=(values,long['used'][doc])
 n64=int(bank[key]['used'][:n].sum())
 n256=int(large[key]['used'][:n].sum()) if large else None
 summary=[];names=[];details=[];ids=[]
 for h,policy in enumerate(POLICIES):
  slots=candidates['map'][h];top=initial[h];stage=candidates['stage'][h]
  support=candidates['anchors'] if policy=='bridge' else np.empty(0,dtype=int)
  support_tok=int(bank[key]['used'][support].sum())
  assert np.array_equal(doc[slots],top[:,:TOP])
  for k in (4,2):
   def record(feature,version,w,order,train,fees):
    score=quality(g,order)
    assert np.array_equal(order[:,k:],top[:,k:])
    assert np.array_equal(np.sort(order[:,:k]),np.sort(top[:,:k]))
    identifier=f'{policy}/{k}/{feature}/{version}'
    assert identifier not in names
    names.append(identifier);details.append(score[:,PART:].astype('f'));ids.append(order[PART:,:10].astype('u2'))
    tails=top[PART:,:k]
    active=bool(np.any(fees) and w)
    train_use=bool(np.any(fees) and version=='tuned')
    test_tokens=int(fees[PART:,:k].sum()) if active else 0
    test_calls=int(tails.size) if active else 0
    train_tokens=int(fees[:PART,:k].sum()) if train_use else 0
    tune_calls=PART*k if train_use else 0
    cost=support_tok+test_tokens+train_tokens
    union=set(support.tolist())
    if active:union.update(tails.ravel().tolist())
    if train_use:union.update(top[:PART,:k].ravel().tolist())
    summary.append(dict(task=task,old=old,new=key,policy=policy,k=k,feature=feature,version=version,weight=w,
                        validation=train if version=='tuned' else '',n=q-PART,
                        ndcg=score[0,PART:].mean(),recall=score[1,PART:].mean(),mrr=score[2,PART:].mean(),
                        anchors=len(support),test_calls=test_calls,tune_calls=tune_calls,distinct=len(union),
                        support_tokens=support_tok,test_tokens=test_tokens,tune_tokens=train_tokens,total_tokens=cost,
                        full_64=n64,fraction_64=cost/n64,full_256=n256 or '',fraction_256=cost/n256 if n256 else '',
                        break_even_queries=(n256-support_tok-train_tokens)/(test_tokens/(q-PART)) if test_tokens and n256 else ''))
   record('initial','fixed',0.,top,None,np.zeros((q,TOP)))
   oracle_scores=g.G[np.arange(len(top))[:,None],top[:,:k]]
   oracle=top.copy()
   oracle[:,:k]=np.take_along_axis(top[:,:k],np.argsort(-oracle_scores,axis=1,kind='stable'),axis=1)
   record('oracle','fixed',0.,oracle,None,np.zeros((q,TOP)))
   lex_controls=[]
   for name,(scores,fees) in flat.items():
    feature=scores[slots]
    record(name,'fixed',1.,reorder(stage,top,feature,k,1.),None,fees[slots])
    train,w=choose(g,stage,top,feature,k)
    tuned=reorder(stage,top,feature,k,w)
    record(name,'tuned',w,tuned,train,fees[slots])
    if name in ('coverage','title'):lex_controls.append((train,name,w,tuned))
   train,choice,w,tuned=max(lex_controls,key=lambda row:row[0])
   record('lex_best','tuned',w,tuned,train,np.zeros((q,TOP)))
   summary[-1]['feature_choice']=choice
 for s in summary:s.setdefault('feature_choice','')
 np.savez_compressed(ROOT/f'{task}_{key}_ranking.npz',names=names,metrics=details,top10=ids)
 return summary
def run(tasks):
 rows=[]
 for task in tasks:
  data,bank=load_corpus(task,64)
  title=bm25([a+' '+b for a,b in zip(data['titles'],data['docs'])],data['queries'])
  ext=Path('../data/index256')
  ok=all((ext/f'{task}_{key}_256.npz').exists() for key in ('mini','e5'))
  large=load_corpus(task,256)[1] if ok else None
  for key in ('mini','e5'):
   if not (ROOT/f'{task}_{key}_pack.npz').exists():continue
   r=one(task,key,data,bank,large,title)
   save(ROOT/f'{task}_{key}_ranking.csv',r)
   rows.extend(r)
   print(task,key,'nDCG at four candidates',[(s['feature'],round(s['ndcg'],5)) for s in r if s['policy']=='bridge' and s['k']==4 and s['version']=='fixed'],flush=True)
 save(ROOT/'scores.csv',rows)
if __name__=='__main__':run(sys.argv[1:] or ['scifact','nfcorpus'])
