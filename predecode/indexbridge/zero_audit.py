"""Recompute all fixed top tens and replay retrieval one question at a time."""
from collections import Counter
import json,re,time
import numpy as np
from pathlib import Path
from zero import Text,blocks,graph
from zero_run import ROOT,TASKS,emit_csv,old_docs
from dataset import fetch_data
from scipy.sparse import csr_matrix
from judge import PART

def audit(path,data):
 with np.load(path,allow_pickle=False) as z:
  m=z['scores'].astype('d')
  top=z['prefixes'][z['index']].astype('i4')
  names=list(z['names']);meta=json.loads(str(z['metadata']))
 n=len(data['docs'])
 where={v:i for i,v in enumerate(data['doc_ids'])}
 truth=np.zeros((meta['test'],n))
 for i,r in enumerate(data['qrels'][PART:]):
  for d,v in r.items():truth[i,where[d]]=v
 weights=1./np.log2(2+np.arange(10))
 ideal=np.sort(truth,axis=1)[:,::-1][:,:10]@weights
 counts=(truth>0).sum(1)
 assert len(set(names))==len(names)
 assert np.isfinite(m).all() and m.min()>=0 and m.max()<=1
 assert top.min()>=0 and top.max()<n and np.all(np.diff(np.sort(top,axis=2),axis=2)>0)
 grades=truth[np.arange(len(truth))[None,:,None],top]
 assert np.max(abs(m[:,0]-(grades@weights)/ideal[None,:]))<2.e-7
 assert np.max(abs(m[:,2]-np.max((grades>0)/np.arange(1,11),axis=2)))<2.e-7
 totals=m[:,1]*counts[None,:]
 assert np.max(abs(totals-np.rint(totals)))<1.e-4
 assert (np.rint(totals)>=(grades>0).sum(2)).all() and (np.rint(totals)<=100).all()
 return dict(zip(names,top)),meta

def standard(a):
 return (a-a.mean())/max(float(np.std(a)),1.e-7)

class Service:
 def __init__(self,docs,X,txt):
  n,d=X.shape
  vec=X.astype('d')-X.astype('d').mean(0)
  cosine=vec/np.linalg.norm(vec,axis=1)[:,None]
  ids=graph(cosine,blocks(docs))
  assert len(ids)==len(docs) and ids.shape[1]==32
  excluded=blocks(docs)
  for i,neighbors in enumerate(ids):
   assert len(set(neighbors))==32 and not (set(neighbors)&set(excluded[i]))
  self.a=csr_matrix((np.ones(ids.size,dtype=np.float32),ids.ravel(),np.arange(0,ids.size+1,32)),shape=(n,n))
  self.x=vec/np.sqrt((vec*vec).sum()/n)
  self.inv=np.linalg.inv(self.x.T@self.x+(n/d)*np.eye(d))
  self.token=txt.transform;self.vocab=txt.vocab;self.p=txt.p
  self.y=txt.y.T.tocsr()
  self.k=ids.shape[1]
  self.orth_error=float(np.linalg.norm((self.x.T@self.x+(n/d)*np.eye(d))@self.inv-np.eye(d)))
  assert self.orth_error<1.e-9
  def storage(a):return sum(u.nbytes for u in (a.data,a.indices,a.indptr))
  self.bytes=dict(sparse_bm=storage(self.y),indices_only=ids.nbytes,unit_csr=storage(self.a),
                  matrix_and_inverse_f64=self.x.nbytes+self.inv.nbytes)
 def parse(self,q):
  words=Counter(self.token(w) for w in re.findall(r'\w+',q.casefold()))
  terms=sorted((self.vocab[t],freq) for t,freq in words.items() if t in self.vocab)
  cols=np.array([i for i,f in terms],dtype='i4')
  freq=np.array([f for i,f in terms],dtype='f')
  return cols,freq
 def rank(self,q,method):
  cols,freq=self.parse(q)
  rows=self.y[cols,:]
  if method=='gate':
   y=rows.toarray()
   count=self.a@(y.T>0).astype('f')
   ratio=(count+4.*self.p[cols])/((self.k+4.)*self.p[cols])
   logsum=np.log(ratio)@freq
   lexical=(y.T*(.5+ratio/(1.+ratio)))@freq
   score=standard(lexical)+standard(logsum)
  else:
   b=np.asarray(freq@rows).ravel()
   if method=='projection':
    z=standard(b.astype('d'))
    score=standard(b)+standard(self.x@(self.inv@(self.x.T@z)))
   else:score=b
  best=np.argsort(-score,kind='stable')[:10]
  return best,score

def run():
 reports=[]
 for task in TASKS:
  data=fetch_data(Path('corpus'),task)
  # This new index sees no query tokens, including those used for training.
  txt=Text(data['docs'],[],True)
  for limit in (256,64):
   for old in ('mini','e5'):
    file=ROOT/f'{task}_{old}_{limit}.npz'
    if not file.exists():continue
    checked,meta=audit(file,data)
    x=old_docs(data,task,limit,old)
    service=Service(data['docs'],x,txt)
    for name in ('bm','gate','projection'):
     deltas=[];times=[];changes=0
     for i,q in enumerate(data['queries'][PART:]):
      begin=time.process_time_ns()
      got,score=service.rank(q,name)
      times.append((time.process_time_ns()-begin)*1.e-6)
      expected=checked[name][i]
      changes+=int((got!=expected).any())
      deltas.append(float(np.max(abs(score[got]-score[expected]))))
     record=dict(task=task,limit=limit,old=old,method=name,n=len(times),checked_all_methods=len(checked),
                 changed_top10=changes,max_gap=max(deltas),cpu_median_ms=np.median(times),
                 cpu_mean_ms=np.mean(times),cpu_p95_ms=np.quantile(times,.95),**service.bytes)
     reports.append(record)
     print(task,limit,old,name,'different',changes,'maxgap',max(deltas),'median',round(np.median(times),3),flush=True)
     assert max(deltas)<2.e-5
    del service,x
 emit_csv(ROOT/'audit.csv',reports)
if __name__=='__main__':run()
