"""Finite migration budget spent on a live stream. The ranking step sees no qrels or later queries."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from bridge import QueryPrior,bm25,Z
from judge import PART,Judgments,load_corpus
from summary import save
import time,sys,os,gc
MODES=('risk','top','lexical','random','upfront','no_old')
def select_candidate(score,b,paid,mode,x,C):
 if mode=='random':raise ValueError('use predetermined order')
 if mode in ('lexical','no_old'):
  return int(np.argmax(np.where(paid,-np.inf,b))),0.
 if mode=='top':
  return int(np.argmax(np.where(paid,-np.inf,score))),0.
 if mode!='risk':raise ValueError(mode)
 order=np.argsort(-score,kind='stable')
 ids=order[:32]
 if paid[ids].all():return int(order[~paid[order]][0]),0.
 d=np.zeros(len(ids));d[:10]=1./np.log2(2+np.arange(10))
 diff=abs(score[ids][:,None]-score[ids][None,:])
 variance=1.+np.sum((x[ids]@C)*x[ids],axis=1)
 sigma=.5*np.sqrt(variance)
 prob=ndtr(-diff/sigma[:,None])
 expected=np.sum(abs(d[:,None]-d[None,:])*prob,axis=1)
 expected[paid[ids]]=-np.inf
 k=int(expected.argmax())
 return int(ids[k]),float(expected[k])

class Service:
 """Simulator exposes the cost and order of each document request. No batch lookup."""
 def __init__(self,documents):
  self._docs=documents
  self.log=[]
 def __call__(self,i):
  self.log.append(int(i))
  return self._docs[i].copy()

class Refresh:
 def __init__(self,mode,service,order,m0,m1,old):
  self.mode=mode;self.m0=m0;self.m1=m1;self.service=service;self.rng=order
  self.seeds=order[:m0]
  self.owned=np.zeros(len(order),dtype=bool)
  self.indices=np.empty(m1,dtype='i4')
  self.samples=None
  self.count=0
  self.C=None;self.X=None
  self.trace=[];self.spent=[]
  for i in order[:(m1 if mode=='upfront' else m0)]:self.pay(int(i))
  if mode!='no_old':
   self.X=old.astype('d')-old[self.seeds].astype('d').mean(0)
   self.rho=m0/old.shape[1]
   a=self.X[self.indices[:self.count]]
   self.C=cho_solve(cho_factor(a.T@a+self.rho*np.eye(a.shape[1])),np.eye(a.shape[1]))
 def pay(self,i):
  assert not self.owned[i] and self.count<self.m1
  item=self.service(i)
  if self.samples is None:self.samples=np.empty((self.m1,len(item)),dtype='d')
  self.indices[self.count]=i;self.samples[self.count]=item
  self.count+=1;self.owned[i]=True
  if self.C is not None:
   a=self.X[i];v=self.C@a
   self.C-=np.outer(v,v)/(1.+v@a)
 def rank(self,q,b,z0):
  a=self.indices[:self.count]
  current=self.samples[:self.count]@q
  t=(current-current[:self.m0].mean())/max(current[:self.m0].std(),1.e-7)
  if self.mode=='no_old':
   h=b[self.seeds];delta=h-h.mean()
   slope=(delta@t[:self.m0])/max(delta@delta,1.e-8)
   signal=slope*(b-h.mean())
  else:
   weights=self.C@(self.X[a].T@t+self.rho*z0)
   signal=self.X@weights
  signal[a]=t
  return b+signal
 def step(self,q,b,z0,ordinal,index,nqueries):
  # What could have been returned without waiting for any additional encoding?
  result=self.rank(q,b,z0)
  first=result.copy()
  target=self.m1 if self.mode=='upfront' else self.m0+(ordinal+1)*(self.m1-self.m0)//nqueries
  while self.count<target:
   if self.mode=='random':i,h=int(self.rng[self.count]),0.
   else:i,h=select_candidate(result,b,self.owned,self.mode,self.X,self.C)
   self.trace.append([ordinal,index,i,int(np.count_nonzero(result>result[i]))+1,result[i],h])
   self.pay(i)
   result=self.rank(q,b,z0)
  assert self.count==target
  self.spent.append(target)
  return result,first
 def finish(self):
  assert self.count==self.m1==self.owned.sum() and np.array_equal(self.service.log,self.indices)
  if self.C is not None:
   A=self.X[self.indices]
   identity=np.eye(self.C.shape[0])
   assert abs((A.T@A+self.rho*identity)@self.C-identity).max()<2.e-10
  return dict(ids=self.indices,trace=np.asarray(self.trace,dtype='d').reshape(-1,6),spent=np.asarray(self.spent))

def stream(mode,bank,prior,q,b,arrival,doc_order,m0,m1):
 unpaired=mode=='no_old'
 service=Service(bank)
 engine=Refresh(mode,service,doc_order,m0,m1,None if unpaired else prior.X)
 score=np.zeros(b.shape,dtype='f');before=score.copy() if mode=='risk' else None
 for step,i in enumerate(arrival):
  z0=None if unpaired else prior.z0[1.][i]
  s,t=engine.step(q[i].astype('d'),b[i].astype('d'),z0,step,int(i),len(arrival))
  score[i]=s
  if before is not None:before[i]=t
 return score,before,engine.finish()

def run_one(task,limit,old,data,bank,bm,path):
 new='e5' if old=='mini' else 'mini'
 judge=Judgments(data['doc_ids'],data['qrels'])
 prior=QueryPrior(bank[old]['docs'],bm[PART:])
 q=bank[new]['queries'][PART:]
 b=prior.b;n=b.shape[1]
 m0,m1=int(np.ceil(n*.02)),int(np.ceil(n*.1))
 arrival=np.random.default_rng(917381).permutation(len(q))
 order=np.random.default_rng(444091).permutation(n)
 out=dict(arrival=arrival,seed=order[:m0],m0=m0,m1=m1)
 summary=[]
 def log(mode,score,paid):
  padded=np.pad(score,((PART,0),(0,0)))
  metrics,top=judge.test(padded)
  out[mode+'_metrics']=metrics.astype('f')
  out[mode+'_top10']=top.astype('u2')
  summary.append(dict(task=task,old=old,mode=mode,queries=len(q),documents=n,updated=len(paid),
                      token_fraction=bank[new]['used'][paid].sum()/bank[new]['used'][:n].sum(),
                      ndcg=metrics[0].mean(),recall=metrics[1].mean(),mrr=metrics[2].mean()))
 for mode in MODES:
  score,before,trace=stream(mode,bank[new]['docs'],prior if mode!='no_old' else None,q,b,arrival,order,m0,m1)
  log(mode,score,trace['ids'])
  if before is not None:log('pre',before,trace['ids'])
  out.update({mode+'_'+k:v for k,v in trace.items()})
  print('online',task,old,mode,'CPU',round(time.process_time(),2),flush=True)
 # These matrices are strictly for the fully paid evaluation controls.
 paid=np.arange(n)
 s=q@bank[new]['docs'].T
 mu=s[:,order[:m0]].mean(1,keepdims=True)
 sd=s[:,order[:m0]].std(1,keepdims=True)
 log('full_seed',b+(s-mu)/np.maximum(sd,1.e-7),paid)
 log('full',b+Z(s),paid)
 log('bm',b,np.array([],dtype=int))
 np.savez_compressed(path,**out)
 save(path.with_suffix('.csv'),summary)
def run(tasks,limit):
 folder=Path('online')/str(limit);folder.mkdir(parents=True,exist_ok=True)
 for task in tasks:
  data,bank=load_corpus(task,limit)
  bm=bm25(data['docs'],data['queries'])
  for old in ('mini','e5'):
   path=folder/f'{task}_{old}.npz'
   if not path.exists():run_one(task,limit,old,data,bank,bm,path)
   gc.collect()
if __name__=='__main__':run(sys.argv[2:] or ['scifact','nfcorpus'],int(sys.argv[1]))
