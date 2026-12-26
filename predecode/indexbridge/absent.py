"""Mechanism audit on relevant items with no exact lexical support."""
from collections import Counter
import copy,re,time,sys,gc,json
import numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix
from reserve import split,TASKS,CHUNK,Text
from reserve_score import rows,Context,progress,lexical
from zero import blocks,graph
from zero_run import old_docs
from bridge import unit,rms,solve,Z,center
from experiment import emit_csv
OUT=Path('absent')
METRICS=('recall100','hit10','restricted_ndcg10','restricted_recall100','found100')
GROUPS=('stem','stem_char')
DRAWS=(280173,280174,280175)

def fourgrams(items):
 for text in items:
  yield Counter(w[i:i+4] for w in re.findall(r'\w+',text.casefold()) for i in range(len(w)-3))
def char_bm(docs,questions):
 vocab={}
 n=len(docs)
 def matrix(items,train):
  lengths=[];idx=[];vals=[];ptr=[0]
  for count in fourgrams(items):
   lengths.append(sum(count.values()))
   for term,number in count.items():
    c=vocab.setdefault(term,len(vocab)) if train else vocab.get(term)
    if c is not None:idx.append(c);vals.append(number)
   ptr.append(len(vals))
  return csr_matrix((np.array(vals,dtype='f'),idx,ptr),shape=(len(items),len(vocab))),np.array(lengths)
 q,_=matrix(questions,True)
 a,sizes=matrix(docs,False)
 idf=np.log((n+1)/(np.bincount(a.indices,minlength=a.shape[1])+.5))
 norm=1.2*(.25+.75*sizes/max(sizes.mean(),1.))
 a.data=(idf[a.indices]*2.2*a.data/(a.data+np.repeat(norm,np.diff(a.indptr)))).astype('f')
 return (q@a.T).toarray()
def restricted(t,ids):
 result=copy.copy(t)
 result.q=t.q[ids]
 result.b=t.b[ids]
 return result

class Conditional:
 def __init__(self,truth,eligible):
  self.targets=truth[None,:,:]*eligible
  self.totals=(self.targets>0).sum(axis=2)
  self.n=truth.shape[0]
  self.eligible=eligible
  self.weight=1./np.log2(2+np.arange(10))
  self.ideal=np.sort(self.targets,axis=2)[:,:,::-1][:,:,:10]@self.weight
  self.ideal=np.maximum(self.ideal,1.e-10)
  self.results={};self.full={};self.done={}
 def add(self,key,s,start=0):
  if key not in self.results:
   self.results[key]=np.zeros((2,len(METRICS),self.n),dtype='f')
   self.full[key]=np.zeros((self.n,10),dtype='u2')
   self.done[key]=np.zeros(self.n,dtype='?')
  assert np.isfinite(s).all()
  for first,ix in rows(len(s)):
   order=np.argsort(-s[ix],axis=1,kind='stable')
   lo=start+first;hi=lo+len(order)
   assert not self.done[key][lo:hi].any()
   self.done[key][lo:hi]=True
   self.full[key][lo:hi]=order[:,:10]
   for tag in (0,1):
    chosen=self.targets[tag,lo:hi]
    standard=np.take_along_axis(chosen,order[:,:100],axis=1)
    available=np.take_along_axis(self.eligible[tag,lo:hi],order,axis=1)
    limited=np.zeros((len(order),100))
    for j in range(len(order)):
     pool=order[j,available[j]][:100]
     limited[j,:len(pool)]=chosen[j,pool]
    count=np.maximum(self.totals[tag,lo:hi],1)
    found=np.count_nonzero(standard>0,axis=1)
    self.results[key][tag,:,lo:hi]=np.stack((found/count,(standard[:,:10]>0).any(1),
                                  (limited[:,:10]@self.weight)/self.ideal[tag,lo:hi],
                                  (limited>0).sum(1)/count,found))
 def save(self,path,fields,keep,meta):
  keys=list(self.results)
  assert all(q.all() for q in self.done.values())
  numeric=np.array([self.results[k] for k in keys])
  tops=np.array([self.full[k] for k in keys])
  assert np.isfinite(numeric).all() and numeric.min()>=0 and numeric[:,:,:4].max()<=1
  np.savez_compressed(path,names=keys,metrics=METRICS,values=numeric,top10=tops,
                      totals=self.totals,eligible=self.eligible.sum(2),keep=keep,
                      cluster=fields['cluster'][keep],strata=fields['strata'][keep],meta=json.dumps(meta))

def intervene(trial,t,old,x,excluded,meta):
 n,d=x.shape
 geom=unit(center(x.astype('d')))
 ids=graph(geom,excluded)
 ctx=Context(t,ids)
 z=rms(x.astype('d'))
 pmap=z@solve(z,n/d,np.eye(d))
 influence=(pmap*z).sum(1)
 # Each permuted operator uses exactly the same document reorder on both sides.
 lengths=np.asarray(t.tf.sum(1)).ravel()
 strata=np.array_split(np.argsort(lengths,kind='stable'),10)
 draws=[]
 for seed in DRAWS:
  rng=np.random.default_rng(seed)
  perm=np.empty(n,dtype='i4')
  for group in strata:perm[group]=rng.permutation(group)
  assert len(set(perm))==n
  signs=np.random.default_rng(seed).choice((-1.,1.),size=(n,1))
  assert np.array_equal(((pmap*signs)*(z*signs)).sum(1),influence)
  draws.append((perm,signs))
 proof=0.
 for i,ix in rows(len(t.b)):
  b=t.b[ix].astype('d')
  base=Z(t.b[ix])
  p=(Z(b)@pmap)@z.T
  direct=((b@pmap)@z.T)/np.maximum(1.e-7,b.std(1,keepdims=True))
  proof=max(proof,float(np.max(abs(p-direct))))
  assert proof<1.e-8
  roc=x[np.argsort(-t.b[ix],axis=1,kind='stable')[:,:10]].mean(1)-x.mean(0)
  for key,extra in [('projection',Z(p)),('L',ctx.evaluate(ix)),('rocchio',Z(roc@x.T)),
                    ('diagonal',Z(b*influence)),('gram',Z((b@z)@z.T))]:
   trial.add(old+'_'+key,base+extra,i)
  for r,(perm,signs) in enumerate(draws):
   change=(b@pmap[perm])@z[perm].T
   signed=((b*signs[:,0])@pmap)@z.T
   trial.add(old+'_length_'+str(r),base+Z(change),i)
   trial.add(old+'_signed_'+str(r),base+Z(signed*signs[:,0]),i)
 meta[old+'_identity_error']=proof

def references(trial,t,task,base,questions):
 from embedding import LM,encode,models_or_fail
 for key in ('mini','e5'):
  models_or_fail(Path('../cache'),key,False)
  lm=LM(key)
  out=encode(lm,dict(docs=[],queries=questions),256)
  y=old_docs(base,task,256,key)
  for i,ix in rows(len(questions)):
   scores=out['queries'][ix]@y.T
   trial.add(key+'_hybrid',Z(t.b[ix])+Z(scores),i)
   trial.add(key+'_dense',scores,i)
  del lm,y,out
  gc.collect()

def run(task):
 base,q,gold,meta,fields=split(task)
 t=Text(base['docs'],q,True,base['titles'])
 b4=char_bm(base['docs'],q)
 locator={v:i for i,v in enumerate(base['doc_ids'])}
 g=np.zeros_like(t.b)
 for i,row in enumerate(gold):
  for k,v in row.items():g[i,locator[k]]=v
 eligible=np.stack((t.b==0,(t.b==0)&(b4==0)))
 targets=(eligible&(g[None,:,:]>0)).sum(axis=2)
 live=t.b.max(1)>0
 examples=[]
 for key in ('train','dev'):
  sel=fields['strata']==key
  if not sel.any():continue
  for mask,condition in zip(targets,GROUPS):
   chosen=(mask>0)&sel&live
   examples.append(dict(task=task,split=key,condition=condition,questions=int(sel.sum()),empty=int((sel&~live).sum()),
                        qualifying=int(chosen.sum()),positive=int((g[sel]>0).sum()),target=int(mask[chosen].sum()),
                        eligible_min=int(eligible[GROUPS.index(condition),chosen].sum(1).min()) if chosen.any() else 0))
 emit_csv(OUT/f'{task}_coverage.csv',examples)
 keep=np.flatnonzero(live&(targets[0]>0))
 progress(task,'conditional',len(keep),examples)
 if len(keep)<50:return
 tq=[q[i] for i in keep]
 trial=Conditional(g[keep],eligible[:,keep])
 t=restricted(t,keep)
 trial.add('char4',b4[keep])
 del g,eligible,b4
 raw=Text(base['docs'],tq,False,base['titles'])
 excluded=blocks(base['docs'])
 lexical(trial,t,raw,excluded)
 del raw
 gc.collect()
 progress(task,'lexical')
 for key in ('mini','e5'):
  intervene(trial,t,key,old_docs(base,task,256,key),excluded,meta)
  gc.collect()
  progress(task,key)
 references(trial,t,task,base,tq)
 trial.save(OUT/f'{task}_conditional.npz',fields,keep,meta)
 progress(task,'complete')
if __name__=='__main__':
 OUT.mkdir(exist_ok=True)
 for task in sys.argv[1:] or TASKS:
  if not (OUT/f'{task}_conditional.npz').exists():run(task);gc.collect()
