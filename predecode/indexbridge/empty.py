"""Measure the tie convention and abstention on no-vocabulary questions."""
from reserve import Evaluation,split,ROOT,Text
from reserve_eval import sample_weights
from zero_run import old_docs
from bridge import Z
from compression import factors,scalar,lexical_basis
from judge import PART
from absent import char_bm
from experiment import emit_csv
from pathlib import Path
import numpy as np
import time,sys
def collect_base(task):
 base,q,gold,meta,fields=split(task)
 dev=fields['strata']
 refq=base['queries'][PART:]
 allq=refq+q
 allg=base['qrels'][PART:]+gold
 labels=np.concatenate((np.array(['test']*len(refq)),dev))
 t=Text(base['docs'],allq,True)
 empty=t.b.max(1)==0
 assert np.array_equal(empty,np.diff(t.q.indptr)==0)
 if task=='nfcorpus':assert np.count_nonzero(empty[len(refq):])==131
 return base,allq,allg,labels,t,empty,len(refq)
def initial(task,old):
 path=Path(f'zero_search/{task}_{old}_256.npz')
 with np.load(path,allow_pickle=False) as z:
  return {str(k):a.astype('d') for k,a in zip(z['names'],z['scores'])}
def additional(task):
 out={}
 for name in ('reference','systems','compress'):
  with np.load(ROOT/f'{task}_{name}.npz',allow_pickle=False) as z:
   out.update({str(k):a.astype('d') for k,a in zip(z['names'],z['scores'])})
 return out
def run():
 reports=[];comparisons=[];counts=[];cost=[]
 for task in ('scifact','nfcorpus'):
  base,q,gold,labels,t,empty,ntest=collect_base(task)
  saved=additional(task)
  idx=np.nonzero(empty)[0]
  successful=np.zeros(len(q),dtype=bool)
  fallback={}
  if task=='nfcorpus' and len(idx):
   start=time.process_time()
   b=char_bm(base['docs'],[q[i] for i in idx])
   success=b.max(1)>0
   successful[idx]=success
   sample=Evaluation(base['doc_ids'],[gold[i] for i in idx],{}, {})
   sample.add('bm',b)
   cost.append(dict(operation='char_bm',cpu=time.process_time()-start,n=len(idx)))
   for old in ('mini','e5'):
    start=time.process_time()
    _,y=factors(old_docs(base,task,256,old))
    w,_=lexical_basis(t.y,y)
    for name,F in [('projection',y),('principal_4',scalar(y[:,:128],4).read()),('lexical_4',scalar(y@w[:,:128],4).read())]:
     sample.add(old+'_'+name,Z(b)+Z((Z(b.astype('d'))@F)@F.T))
    cost.append(dict(operation=old+'_fit_and_score',cpu=time.process_time()-start,n=len(idx)))
   for k,v in sample.scores.items():
    f=np.zeros((3,len(q)))
    f[:,idx[success]]=v[:,success]
    fallback[k]=f
  for part in ('test','train','dev'):
   mask=labels==part
   if not mask.sum():continue
   n=mask.sum();e=int((empty&mask).sum())
   info=dict(task=task,split=part,n=n,empty=e)
   counts.append(dict(**info,matched=n-e,recovered_char4=int((successful&mask).sum())))
   modes={'stable':mask,'abstain':mask,'in_vocab':mask&~empty}
   if fallback:modes['char4']=mask
   for mode,sel in modes.items():
    draw=sample_weights(np.arange(int(sel.sum())),334655)
    for old,new in (('mini','e5'),('e5','mini')):
     first=initial(task,old)
     def joined(k,k0):
      return np.concatenate((first[k0],saved[k]),axis=1)
     current=joined(old+'_hybrid','existing')
     updated=joined(new+'_hybrid','updated')
     for method in ('bm','projection','lexical_4','principal_4'):
      compact=method in ('lexical_4','principal_4')
      if compact and part=='test':continue
      key='bm' if method=='bm' else old+'_'+method
      if compact:
       scores=np.concatenate((np.zeros((3,ntest)),saved[key]),axis=1)
      else:scores=joined(key,method)
      if mode=='abstain':scores[:,empty]=0.
      elif mode=='char4':scores[:,empty]=fallback[key][:,empty]
      val=scores[:,sel]
      nd,re,mrr=val.mean(1)
      common=dict(**info,old=old,mode=mode,method=method,used=int(sel.sum()))
      reports.append(dict(**common,ndcg=nd,recall=re,mrr=mrr))
      for control,other in [('existing',current),('updated',updated)]:
       gap=val-other[:,sel]
       lo,hi=np.quantile(draw@gap[0],[.025,.975])
       comparisons.append(dict(**common,control=control,ndcg=gap[0].mean(),lo=lo,hi=hi,recall=gap[1].mean(),mrr=gap[2].mean()))
  print(task,len(q),'empty',int(empty.sum()),'char4 matches',int(successful.sum()),flush=True)
 for name,rows in [('coverage',counts),('summary',reports),('pairs',comparisons),('cost',cost)]:
  emit_csv(ROOT/f'empty_{name}.csv',rows)
if __name__=='__main__':run()
