"""Only public scholarly retrieval benchmarks. No embeddings or text in the output."""
import io,requests,json,hashlib,time,gc,sys,resource
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.sparse import issparse
import pyarrow.parquet as pq
from dataset import canon,digest_ids
from bridge import unit,center,Z
from zero import Text,blocks,adjacency
from reserve_score import Context
from compression import factors,lexical_basis,scalar,product

EXTERNAL=json.loads(Path('external_input.json').read_text())
EXSTART=time.monotonic()
def note(*msg):
 print(*msg,'elapsed',round(time.monotonic()-EXSTART,1),'peakRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def source_bytes(record):
 for trial in range(5):
  try:
   r=requests.get(record['url'],timeout=150)
   r.raise_for_status()
   assert hashlib.sha256(r.content).hexdigest()==record['sha']
   return r.content
  except Exception:
   if trial==4:raise
   time.sleep(2**trial)
def public_data(task):
 files=EXTERNAL[task]
 def text_table(key):
  content=source_bytes(files[key])
  columns=['_id','text']+(['title'] if task=='scidocs' else [])
  data=pq.read_table(io.BytesIO(content),columns=columns,use_threads=False).to_pydict()
  names=list(map(str,data['_id']))
  assert len(names)==len(set(names))
  titles=[(s or '').strip() for s in data.get('title',['']*len(names))]
  texts=[(a+' '+(b or '').strip()).strip() for a,b in zip(titles,data['text'])]
  return names,titles,texts
 ids,titles,docs=text_table('corpus')
 keys,_,queries=text_table('queries')
 obj=source_bytes(files['qrels'])
 if task=='scidocs':
  import csv
  labels=list(csv.DictReader(io.StringIO(obj.decode('utf-8')),delimiter='\t'))
 else:labels=pq.read_table(io.BytesIO(obj),use_threads=False).to_pylist()
 mapped={k:i for i,k in enumerate(ids)}
 pairs=defaultdict(dict)
 unknown=0;repeats=0
 for line in labels:
  q=str(line['query-id']);d=str(line['corpus-id']);score=float(line['score'])
  if d not in mapped:
   unknown+=1
   assert score<=0
   continue
  if q==d and task=='scidocs':
   assert score<=0
   continue
  ix=mapped[d]
  repeats+=int(ix in pairs[q])
  pairs[q][ix]=max(pairs[q].get(ix,0.),score)
 assert set(pairs)==set(keys)
 assert (len(ids),len(keys))==((25657,1000) if task=='scidocs' else (5544,60))
 all_ids=np.arange(len(ids),dtype='i4')
 candidates=[];truth=[]
 for q in keys:
  row=pairs[q]
  if task=='doris':cand=np.array(sorted(row),dtype='i4')
  elif q in mapped:cand=all_ids[all_ids!=mapped[q]]
  else:cand=all_ids
  assert len(cand)>=10 and max(row.values())>0
  candidates.append(cand)
  truth.append({k:v for k,v in row.items() if v>0})
 metrics=dict(dataset=task,queries=len(keys),documents=len(ids),doc_hash=digest_ids(ids),query_hash=digest_ids(keys),
              duplicate_docs=len(ids)-len(set(map(canon,docs))),duplicate_queries=len(keys)-len(set(map(canon,queries))),
              self_ids=len(set(keys)&set(ids)),unknown_zero=unknown,duplicate_pairs=repeats,empty_docs=sum(not s for s in docs),
              min_candidates=min(map(len,candidates)),max_candidates=max(map(len,candidates)),positive=sum(map(len,truth)))
 return dict(ids=ids,keys=keys,titles=titles,docs=docs,queries=queries,candidates=candidates,truth=truth,meta=metrics)

class ExternalRanking:
 def __init__(self,data):
  self.meta=data['meta']
  self.pool=data['candidates'];self.truth=data['truth']
  self.d=1./np.log2(2+np.arange(10))
  self.ideal=np.array([self.d[:len(v)]@sorted(v.values(),reverse=True)[:10] for v in self.truth])
  self.tops={};self.scores={};self.complete={}
 def add(self,key,s,start=0):
  assert np.isfinite(s).all() and s.shape[1]==self.meta['documents']
  if key not in self.tops:
   n=self.meta['queries']
   self.tops[key]=np.empty((n,10),dtype='u2')
   self.scores[key]=np.empty((4,n),dtype='f')
   self.complete[key]=np.zeros(n,dtype='?')
  for j,values in enumerate(s):
   i=start+j
   assert not self.complete[key][i]
   cand=self.pool[i];row=self.truth[i]
   order=cand[np.argsort(-values[cand],kind='stable')[:100]]
   gains=np.array([row.get(int(doc),0.) for doc in order])
   self.tops[key][i]=order[:10]
   self.scores[key][:,i]=((gains[:10]@self.d)/self.ideal[i],np.count_nonzero(gains)/len(row),
                         np.max((gains[:10]>0)/np.arange(1,11)),float(gains[:10].max()==max(row.values())))
   self.complete[key][i]=True
 def write(self,target):
  names=list(self.tops)
  assert all(q.all() for q in self.complete.values())
  m=np.array([self.scores[k] for k in names])
  assert np.isfinite(m).all() and m.min()>=0 and m.max()<=1
  np.savez_compressed(target,names=names,metrics=m,top10=np.array([self.tops[k] for k in names]),meta=json.dumps(self.meta,sort_keys=True))
  note('saved',target,len(names),'methods')

def graph_exact(geometry,excluded):
 n=geometry.shape[0]
 rows=np.empty((n,32),dtype='i4')
 for i in range(0,n,128):
  last=min(n,i+128);col=np.arange(last-i)[:,None]
  scores=geometry[i:last]@geometry.T
  if issparse(scores):scores=scores.toarray()
  for a in range(i,last):scores[a-i,excluded[a]]=-np.inf
  ids=np.argpartition(-scores,32,axis=1)[:,:33]
  values=scores[col,ids]
  order=np.lexsort((ids,-values),axis=1)
  top=ids[col,order]
  tie=scores[col,top[:,31:32]]==scores[col,top[:,32:33]]
  top=top[:,:32]
  if tie.any():top[tie.ravel()]=np.argsort(-scores[tie.ravel()],kind='stable')[:,:32]
  rows[i:last]=top
 return rows
def ex_rows(n):
 for i in range(0,n,64):yield i,slice(i,min(i+64,n))

def fixed_lexical(trial,data,t,excluded):
 raw=Text(data['docs'],data['queries'],False)
 trial.add('raw',raw.b)
 del raw
 trial.add('bm',t.b)
 if trial.meta['dataset']=='scidocs':trial.add('title',t.title())
 trial.add('rm3',t.feedback())
 note('lexical base')
 lex=t.tfidf(t.tf)
 ids=graph_exact(lex,excluded)
 ctx=Context(t,ids)
 for i,ix in ex_rows(len(t.b)):
  trial.add('lex_L',Z(t.b[ix])+ctx.evaluate(ix),i)
 note('lexical context')

def dense_reference(trial,t,key,docs,query):
 for i,ix in ex_rows(len(t.b)):
  s=query[ix]@docs.T
  trial.add(key+'_hybrid',Z(t.b[ix])+Z(s),i)
  trial.add(key+'_dense',s,i)
def retained_index(trial,t,key,docs,excluded):
 n,d=docs.shape
 cols=t.df<=.1*n
 m=np.asarray((t.q[:,cols]>0).sum(axis=1)).ravel()
 ids=graph_exact(unit(center(docs.astype('d'))),excluded)
 ctx=Context(t,ids)
 _,y=factors(docs)
 for i,ix in ex_rows(len(t.b)):
  b=Z(t.b[ix])
  p=Z((Z(t.b[ix].astype('d'))@y)@y.T)
  l=ctx.evaluate(ix)
  v=m[ix,None]/(5.+m[ix,None])
  roc=docs[np.argsort(-t.b[ix],axis=1,kind='stable')[:,:10]].mean(1)-docs.mean(0)
  for name,extra in [('projection',p),('L',l),('F',Z((1.-v)*p+v*l)),('rocchio',Z(roc@docs.T))]:
   trial.add(key+'_'+name,b+extra,i)
 del ctx,ids
 note(key,'no calls')
 w,_=lexical_basis(t.y,y)
 for suffix,code in [('principal',scalar(y[:,:128],4)),('lexical',scalar(y@w[:,:128],4)),('pq',product(y))]:
  z=code.read()
  for i,ix in ex_rows(len(t.b)):
   b=Z(t.b[ix]);s=(Z(t.b[ix].astype('d'))@z)@z.T
   trial.add(key+'_'+suffix,b+Z(s),i)
  trial.meta[key+'_'+suffix+'_bytes']=len(code.payload)
 note(key,'compressed')

def execute_external(task,weights,out,fetch_weights=False):
 data=public_data(task)
 trial=ExternalRanking(data)
 note(task,'source',trial.meta)
 text=Text(data['docs'],data['queries'],True,data['titles'])
 excluded=blocks(data['docs'])
 fixed_lexical(trial,data,text,excluded)
 out.mkdir(parents=True,exist_ok=True)
 target=out/f'{task}_external.npz'
 trial.write(target)
 for key in ('mini','e5'):
  models_or_fail(weights,key,fetch_weights)
  lm=LM(key)
  start_local=time.monotonic()
  bank=encode(lm,data,256)
  elapsed=time.monotonic()-start_local
  del lm
  trial.meta[key]=dict(model=WEIGHTS[key],tokens=int(bank['used'].sum()),seconds=elapsed,
                       truncated=int((bank['lengths']>256).sum()))
  dense_reference(trial,text,key,bank['docs'],bank['queries'])
  retained_index(trial,text,key,bank['docs'],excluded)
  trial.write(target)
  del bank
  gc.collect()
if __name__=='__main__':
 from embedding import models_or_fail,LM,encode,WEIGHTS
 for dataset in sys.argv[1:] or ['doris']:
  execute_external(dataset,Path('../cache'),Path('external'))
