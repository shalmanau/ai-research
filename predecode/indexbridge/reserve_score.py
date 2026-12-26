"""Measure non-neural retrieval on held-out questions, excluding any encoder import."""
import gc,time,sys,resource
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from reserve import Evaluation,split,ROOT,TASKS,CHUNK,Text
from zero import blocks,graph,adjacency
from zero_run import old_docs
from bridge import unit,center,rms,solve,Z
START=time.process_time()

def progress(*items):
 print(*items,'CPU',round(time.process_time()-START,2),'maxRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)

def rows(n):
 for i in range(0,n,CHUNK):yield i,slice(i,min(i+CHUNK,n))

def top_dense(dot,excluded,k=32):
 out=np.empty((len(dot),k),dtype='i4')
 for i,values in enumerate(dot):
  old=values[excluded[i]]
  values[excluded[i]]=-np.inf
  out[i]=np.argsort(-values,kind='stable')[:k]
  values[excluded[i]]=old
 return out

class Context:
 def __init__(self,t,ids):
  self.a=adjacency(ids,t.n)
  self.k=ids.shape[1];assert self.k==32
  cols=np.unique(t.q.indices)
  self.q=t.q[:,cols].astype('d')
  binary=t.tf[:,cols].copy()
  binary.data[:]=1.
  count=(self.a@binary).tocsr()
  count.data=np.log1p(count.data/(4*t.p[cols][count.indices]))
  self.score=count.T
 def evaluate(self,ix):
  # The omitted constant is independent of the document and cancels in Z.
  return Z((self.q[ix]@self.score).toarray())
 def mean(self,b):
  return Z((self.a@b.T).T/self.k)

def lexical(trial,t,raw,excluded):
 trial.add('bm',t.b)
 trial.add('raw',raw.b)
 trial.add('title',t.title())
 trial.add('rm3',t.feedback())
 lex=t.tfidf(t.tf)
 gram=(lex@lex.T).toarray()
 ids=top_dense(gram,excluded)
 ctx=Context(t,ids)
 # Exact kernel ridge on the centered trace-normalized TFIDF Gram.
 g=gram.astype('d')
 del gram
 g-=g.mean(0)
 g-=g.mean(1)[:,None]
 n=t.n
 g*=n/g.trace()
 g[np.diag_indices(n)]+=n/384.
 fac=cho_factor(g,lower=True,check_finite=False)
 del g
 for i,ix in rows(len(t.b)):
  b=Z(t.b[ix])
  p=Z(t.b[ix].astype('d'))
  h=p-(n/384.)*cho_solve(fac,p.T,check_finite=False).T
  trial.add('lex_projection',b+Z(h),i)
  trial.add('lex_L',b+ctx.evaluate(ix),i)
  trial.add('lex_mean',b+ctx.mean(t.b[ix]),i)

def legacy(trial,t,old,x,excluded,m):
 n,d=x.shape
 geom=unit(center(x.astype('d')))
 ids=graph(geom,excluded)
 ctx=Context(t,ids)
 z=rms(x.astype('d'))
 inverse=solve(z,n/d,np.eye(d))
 pmap=z@inverse
 for i,ix in rows(len(t.b)):
  b=Z(t.b[ix])
  p=Z((Z(t.b[ix].astype('d'))@pmap)@z.T)
  l=ctx.evaluate(ix)
  v=m[ix,None]/(5.+m[ix,None])
  roc=x[np.argsort(-t.b[ix],axis=1,kind='stable')[:,:10]].mean(1)-x.mean(0)
  for key,extra in [('projection',p),('L',l),('F',Z((1.-v)*p+v*l)),('half',Z(p+l)),
                    ('opposite',Z(v*p+(1.-v)*l)),('rocchio',Z(roc@x.T)),('mean',ctx.mean(t.b[ix]))]:
   trial.add(old+'_'+key,b+extra,i)
 del ctx
 perm=np.random.default_rng(128351).permutation(n)
 wrong=Context(t,graph(geom[perm],excluded))
 for i,ix in rows(len(t.b)):
  trial.add(old+'_scrambled',Z(t.b[ix])+wrong.evaluate(ix),i)

def run(task):
 base,q,gold,meta,fields=split(task)
 t=Text(base['docs'],q,True,base['titles'])
 raw=Text(base['docs'],q,False,base['titles'])
 mask=t.df<=.1*t.n
 m=np.asarray((t.q[:,mask]>0).sum(axis=1)).ravel()
 fields['m']=m.astype('i4')
 excluded=blocks(base['docs'])
 trial=Evaluation(base['doc_ids'],gold,fields,meta)
 progress(task,'text',len(q),t.n)
 t0=time.process_time()
 lexical(trial,t,raw,excluded)
 meta['lexical_cpu']=time.process_time()-t0
 del raw
 gc.collect()
 progress(task,'lexical')
 for key in ('mini','e5'):
  t0=time.process_time()
  legacy(trial,t,key,old_docs(base,task,256,key),excluded,m)
  meta[key+'_cpu']=time.process_time()-t0
  gc.collect()
  progress(task,key)
 assert 'torch' not in sys.modules and 'transformers' not in sys.modules
 trial.write(ROOT/f'{task}_systems.npz')
if __name__=='__main__':
 ROOT.mkdir(exist_ok=True)
 for task in sys.argv[1:] or TASKS:
  if not (ROOT/f'{task}_systems.npz').exists():run(task)
