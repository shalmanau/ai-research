"""Fit zero-neural-call systems on text plus old document rows. Evaluate later."""
import json,time,sys,gc,resource
from pathlib import Path
import numpy as np
from dataset import fetch_data,digest_ids
from judge import load_corpus,PART,Judgments
from bridge import Z
from experiment import emit_csv
from zero import Text,timed,blocks,lexical,old_only
ROOT=Path('zero_search')
TASKS=('scifact','nfcorpus')
G=(0,.25,.5,.75,1.)
START=time.process_time()

def old_docs(data,task,limit,old):
 # npz is opened lazily, no lookup of any query representation.
 p=Path('local' if limit==64 else '../data/index256')/f'{task}_{old}_{limit}.npz'
 with np.load(p,allow_pickle=False) as z:
  m=json.loads(str(z['meta']))
  assert (m['dataset'],m['key'],m['max_len'])==(task,old,limit)
  assert m['doc_hash']==digest_ids(data['doc_ids']) and m['audit']==data['audit']
  x=z['docs']
  assert x.shape==(len(data['doc_ids']),384) and np.max(np.abs(np.linalg.norm(x,axis=1)-1))<2.e-5
 return x

def verify(*gen):
 seen=set()
 for series in gen:
  for name,first,second in series:
   assert name not in seen;seen.add(name)
   assert np.isfinite(first).all() and (second is None or np.isfinite(second).all())
   yield name,first,second

class Scores:
 def __init__(self,j):
  self.j=j
  self.rows={}
  self.top={}
 def add(self,name,s,w=-1.,train=None,source=''):
  if train is None:train=self.j.training(s[:PART])
  m,top=self.j.test(s)
  self.rows[name]=(w,train,m.astype('f'),source)
  self.top[name]=top.astype('u2')
 def measures(self,series):
  for name,a,b in verify(series):
   if b is None:
    self.add(name,a)
    continue
   x,y=Z(a),Z(b)
   choices=[self.j.training((1-w)*x[:PART]+w*y[:PART]) for w in G]
   w=G[int(np.argmax(choices))]
   self.add(name,.5*(x+y),.5,choices[2])
   if w==.5:self.alias(name+'_tuned',name)
   else:self.add(name+'_tuned',(1-w)*x+w*y,w,max(choices))
 def alias(self,dst,src):
  w,t,m,_=self.rows[src]
  self.rows[dst]=(w,t,m,src)
  self.top[dst]=self.top[src]
 def selector(self,name,options):
  self.alias(name,max(options,key=lambda k:self.rows[k][1]))
 def clone(self):
  n=Scores(self.j)
  n.rows=self.rows.copy()
  n.top=self.top.copy()
  return n
 def write(self,path,meta):
  names=list(self.rows)
  records=[];scores=[]
  for key in names:
   w,t,m,source=self.rows[key]
   nd,re,rr=m.astype('d').mean(1)
   scores.append(m)
   records.append(dict(method=key,weight=w if w>=0 else '',source=source,train=t,n=m.shape[1],ndcg=nd,recall=re,mrr=rr))
  emit_csv(path.with_suffix('.csv'),records)
  top=np.array([self.top[k] for k in names])
  stored,index=np.unique(top.reshape(-1,10),axis=0,return_inverse=True)
  assert len(stored)<65536
  np.savez_compressed(path.with_suffix('.npz'),names=names,scores=np.array(scores),prefixes=stored,
                      index=index.astype('u2').reshape(top.shape[:2]),metadata=json.dumps(meta,sort_keys=True))
  print(path,'methods',len(names),'CPU',round(time.process_time()-START,2),'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

def references(bank,old,new,txt,raw):
 for name,key in [('updated',new),('existing',old)]:
  neural=bank[key]['queries']@bank[key]['docs'].T
  yield name,txt.b,neural
  yield name+'_raw',raw.b,neural
  yield name+'_dense',neural,None

def run(task,limits):
 data=fetch_data(Path('corpus'),task)
 j=Judgments(data['doc_ids'],data['qrels'])
 scores=Scores(j)
 meta={'task':task,'documents':len(data['docs']),'test':len(data['queries'])-PART,'train':PART}
 begin=time.process_time()
 raw=Text(data['docs'],data['queries'],False,data['titles'])
 begin=timed(meta,'raw_text',begin)
 txt=Text(data['docs'],data['queries'],True,data['titles'])
 begin=timed(meta,'stem_text',begin)
 excluded=blocks(data['docs'])
 meta['vocabulary']=len(txt.vocab)
 meta['stemmed_terms_test']=int(txt.q[PART:].sum())
 meta['query_cols']=len(np.unique(txt.q.indices))
 scores.measures(lexical(txt,raw,excluded,meta))
 baseline=list(scores.rows)
 scores.selector('lex_winner',baseline)
 print(task,'lexical ready',round(time.process_time()-START,2),flush=True)
 for limit in limits:
  for old,new in (('mini','e5'),('e5','mini')):
   path=ROOT/f'{task}_{old}_{limit}'
   if path.with_suffix('.npz').exists():continue
   stats=dict(meta,limit=limit,old=old,new=new)
   store=scores.clone()
   X=old_docs(data,task,limit,old)
   store.measures(old_only(txt,raw,excluded,X,stats))
   candidates=[k for k in store.rows if not k.startswith(('gate','permuted')) and k!='lex_winner']
   store.selector('zero_control',candidates)
   store.selector('zero_winner',list(store.rows))
   # The two original services are available to the evaluator from here only.
   _,bank=load_corpus(task,limit)
   assert np.array_equal(X,bank[old]['docs'])
   store.measures(references(bank,old,new,txt,raw))
   store.write(path,stats)
   del bank,store,X
   gc.collect()
if __name__=='__main__':
 ROOT.mkdir(exist_ok=True)
 limits=[int(x) for x in sys.argv[1:]] or [256,64]
 assert all(k in (64,256) for k in limits)
 for task in TASKS:run(task,limits)
