"""One-request RM3-style lexical control against 16-byte and 64-byte search factors."""
from pathlib import Path
from collections import Counter
import itertools,time,gc,sys,re
import numpy as np
from scipy.special import softmax
from scipy.sparse import csr_matrix
from zero import Text,length
from reserve import split,ROOT
from retired_search import Service,pack_index
from zero_run import old_docs
from judge import Judgments
from experiment import emit_csv
from reserve_eval import sample_weights
FIXED=(10,'softmax',10,.5)
CHOICES=(5,10,20,50),('softmax','uniform'),(5,10,20),(0.,.1,.25,.5,.75,.9)
START=time.process_time()
def sparse_bytes(x):return sum(r.nbytes for r in (x.indptr,x.indices,x.data))
class Expansion:
 def __init__(self,t):
  self.vocab=t.vocab;self.token=t.transform
  self.rows=t.y.T.tocsr()
  mask=(t.df<=.1*t.n)&(t.tokens>=2)
  h=t.tf.copy();h.data*=mask[h.indices];h.eliminate_zeros()
  self.tf=h.multiply((1/np.maximum(1.,length(h)))[:,None]).tocsr()
  self.extra_bytes=sparse_bytes(self.tf)
 def expanded(self,raw,nd,mode,nt):
  best=np.argsort(-raw,axis=1,kind='stable')[:,:nd]
  values=np.take_along_axis(raw,best,axis=1).astype('d')
  weights=softmax(values,axis=1) if mode=='softmax' else np.full(values.shape,1./nd)
  w=csr_matrix((weights.ravel(),best.ravel(),np.arange(0,best.size+1,nd)),shape=raw.shape)
  z=(w@self.tf).tocsr();z.sort_indices()
  for i,sig in enumerate(raw):
   row=z.data[z.indptr[i]:z.indptr[i+1]]
   if not np.any(sig):row[:]=0.
   elif len(row)>nt:row[np.argsort(-row,kind='stable')[nt:]]=0.
   if len(row):row/=max(row.sum(),1.e-10)
  z.eliminate_zeros()
  return z
 def score(self,query,settings):
  words=Counter(self.token(w) for w in re.findall(r'\w+',query.casefold()))
  terms=sorted((self.vocab[t],freq) for t,freq in words.items() if t in self.vocab)
  if not terms:return None
  cols=np.array([i for i,f in terms],dtype='i4')
  freq=np.array([f for i,f in terms],dtype='f')
  orig=csr_matrix((freq/freq.sum(),cols,[0,len(cols)]),shape=(1,len(self.vocab)))
  rows=self.rows[cols];raw=np.asarray(freq@rows).ravel()
  if not settings[3]:return raw/freq.sum()
  z=self.expanded(raw[None,:],*settings[:3])
  alpha=settings[-1]
  # Multiplication by selected rows only. This avoids scanning all term/document postings.
  sparse=(orig*(1-alpha)+z*alpha).tocsr();sparse.sort_indices()
  return np.asarray(sparse.data@self.rows[sparse.indices]).ravel()
 def fit(self,t,j):
  orig=t.q.multiply((1/np.maximum(1.,length(t.q)))[:,None])
  a=(orig@self.rows).toarray().astype('d')
  scores=[]
  for n,m,k in itertools.product(*CHOICES[:3]):
   z=self.expanded(t.b,n,m,k)
   b=(z@self.rows).toarray()
   for w in CHOICES[3]:
    value=j.training(a*(1.-w)+b*w)
    scores.append(dict(articles=n,weighting=m,terms=k,alpha=w,ndcg=value))
  return scores
def methods_from_training(task,base):
 train=Text(base['docs'],base['queries'][:96],True)
 gold=Judgments(base['doc_ids'],base['qrels'][:96])
 ranker=Expansion(train)
 scores=ranker.fit(train,gold)
 emit_csv(ROOT/f'{task}_lexical_training.csv',scores)
 best=max(scores,key=lambda r:r['ndcg'])
 tuned=tuple(best[k] for k in ('articles','weighting','terms','alpha'))
 print(task,'train',best,'CPU',round(time.process_time()-START,1),flush=True)
 legacy=old_docs(base,task,256,'mini')
 ids,docs=base['doc_ids'],base['docs']
 bm=Service(ids,docs,pack_index(ids,docs,legacy,'bm25',train),train)
 models={'bm':bm.score,'rm3':lambda q:ranker.score(q,FIXED),'tuned':lambda q:ranker.score(q,tuned)}
 costs={'bm':(0,0),'rm3':(0,ranker.extra_bytes),'tuned':(0,ranker.extra_bytes)}
 for key in ('mini','e5'):
  arr=old_docs(base,task,256,key)
  for suffix,mode in [('direct','principal2'),('principal_4','principal4')]:
   name=key+'_'+suffix
   probe=Service(ids,docs,pack_index(ids,docs,arr,mode,train),train)
   models[name]=probe.score
   costs[name]=(probe.file_bytes,probe.extra_bytes)
 for query in base['queries'][:4]:
  for search in models.values():search(query)
 return models,costs

def audit(task,names,ids,active,metrics):
 changed=[]
 for file in ('systems','compress','residual'):
  with np.load(ROOT/f'{task}_{file}.npz',allow_pickle=False) as z:
   for label,idx,gold in zip(z['names'],z['tops'],z['scores']):
    if label not in names:continue
    j=names.index(label)
    other=idx[active];use=ids[j,active]
    diff=abs(metrics[j][:,active]-gold[:,active])
    mismatch=(other!=use).any(1)
    changed.append(dict(task=task,method=label,active=active.sum(),top_changed=mismatch.sum(),
                ndcg_changed=(diff[0]>1.e-6).sum(),recall_changed=(diff[1]>1.e-6).sum(),
                max_abs=float(diff.max()),mean_abs_ndcg=float(diff[0].mean())))
 assert {x['method'] for x in changed}==set(names)-{'tuned'}
 emit_csv(ROOT/f'{task}_lexical_audit.csv',changed)
def aggregate(task,names,strata,metrics,cpu,costs):
 summary=[];pairs=[]
 for part in ('train','dev'):
  keep=strata==part;n=keep.sum()
  if not n:continue
  info=dict(task=task,split=part,queries=n)
  for name,trial,cost in zip(names,metrics,cpu):
   vals=trial[:,keep].mean(1)
   summary.append(dict(**info,method=name,ndcg=vals[0],recall=vals[1],mrr=vals[2],
       cpu_median_ms=np.median(cost[keep]),cpu_mean_ms=cost[keep].mean(),
       extra_file=costs[name][0],extra_runtime=costs[name][1]))
  links=[(a,b) for a in range(3,len(names)) for b in range(3)]
  diff=np.stack([(metrics[a]-metrics[b])[:,keep] for a,b in links])
  reps=(diff.reshape(-1,n)@sample_weights(np.arange(n),334655).T).reshape(len(links),3,-1)
  lo,hi=np.quantile(reps,[.025,.975],axis=2)
  for i,(a,b) in enumerate(links):
   row=dict(**info,a=names[a],b=names[b])
   for j,label in enumerate(('ndcg','recall','mrr')):
    row[label]=diff[i,j].mean();row[label+'_lo']=lo[i,j];row[label+'_hi']=hi[i,j]
   pairs.append(row)
 emit_csv(ROOT/f'{task}_lexical_summary.csv',summary)
 emit_csv(ROOT/f'{task}_lexical_pairs.csv',pairs)
def run(task):
 base,q,gold,meta,fields=split(task)
 models,costs=methods_from_training(task,base)
 names=list(models)
 j=Judgments(base['doc_ids'],gold)
 cpu=np.zeros((len(names),len(q)))
 ranks=np.full((len(names),len(q),10),-1,dtype='i2')
 metrics=np.zeros((len(names),3,len(q)))
 rng=np.random.default_rng(349153)
 for h,i in enumerate(rng.permutation(len(q))):
  for m in rng.permutation(len(names)):
   begin=time.process_time_ns()
   score=models[names[m]](q[i])
   if score is not None:idx=np.argsort(-score,kind='stable')[:100]
   cpu[m,i]=(time.process_time_ns()-begin)*1.e-6
   if score is None:continue
   ranks[m,i]=idx[:10]
   grades=j.G[i,idx]
   metrics[m,:,i]=((grades[:10]@j.dc)/j.ideal[i],np.count_nonzero(grades)/j.total[i],
                    np.max((grades[:10]>0)/np.arange(1,11)))
  if h%500==499:print(task,'questions',h+1,'CPU',round(time.process_time()-START,1),flush=True)
 active=ranks[0,:,0]>=0
 assert ((ranks[:,:,0]>=0)==active[None,:]).all()
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules
 np.savez_compressed(ROOT/f'{task}_lexical.npz',names=names,metrics=metrics.astype('f'),
                     top10=ranks,active=active,cpu=cpu.astype('f'),strata=fields['strata'])
 audit(task,names,ranks,active,metrics)
 aggregate(task,names,fields['strata'],metrics,cpu,costs)
 print(task,'completed CPU',round(time.process_time()-START,1),flush=True)
if __name__=='__main__':
 for task in sys.argv[1:] or ('nfcorpus','scifact'):run(task);gc.collect()
