"""No encoder inference. Inputs are old document vectors and public text only.

The evaluation driver handles references, labels and training after receiving
one matrix of search scores at a time. This module never receives a model, a
new document vector, a query vector or a relevance label.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import re,sys,time,hashlib
import numpy as np
from scipy.sparse import csr_matrix,issparse
from scipy.special import softmax
from bridge import unit,center,rms,solve,Z
from get_stemmer import dest,digest
K=32; ALPHA=4.;F=np.float32

def timed(stats,name,t0):
 stats[name]=float(round(time.process_time()-t0,6))
 return time.process_time()

def snowball():
 if dest.exists():
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
  sys.path.insert(0,str(dest.absolute()))
 from snowballstemmer.english_stemmer import EnglishStemmer
 obj=EnglishStemmer()
 return lru_cache(maxsize=200000)(obj.stemWord)

def length(x):
 return np.asarray(x.sum(axis=1)).ravel()

def normalize(x):
 norm=np.sqrt(length(x.multiply(x)))
 return x.multiply((1/np.maximum(norm,1.e-8))[:,None]).tocsr()

class Text:
 def __init__(self,docs,queries,stem=False,titles=None):
  vocab={}; transform=snowball() if stem else (lambda token:token)
  def counts(data,fit=False):
   cols=[];starts=[0];values=[]
   for text in data:
    for t,num in Counter(transform(a) for a in re.findall(r'\w+',text.casefold())).items():
     pos=vocab.setdefault(t,len(vocab)) if fit else vocab.get(t)
     if pos is None:continue
     cols.append(pos);values.append(num)
    starts.append(len(cols))
   out=csr_matrix((np.array(values,dtype=F),cols,starts),shape=(len(data),len(vocab)))
   out.sort_indices()
   return out
  self.n=len(docs)
  self.tf=counts(docs,True)
  self.q=counts(queries)
  self.titles=counts(titles) if titles is not None else None
  self.tokens=np.array([len(w) for w in vocab],dtype='i4')
  self.df=np.bincount(self.tf.indices,minlength=len(vocab))
  self.p=(self.df+.5)/(self.n+1)
  self.idf=(-np.log(self.p)).astype(F)
  self.vocab=vocab;self.transform=transform
  self.y=self.bm25(self.tf)
  self.b=(self.q@self.y.T).toarray()
 def bm25(self,x,k1=1.2,b=.75):
  size=length(x)
  adjust=k1*((1-b)+b*size/max(size.mean(),1.))
  y=x.copy()
  y.data=self.idf[y.indices]*(k1+1)*x.data/(x.data+np.repeat(adjust,np.diff(x.indptr)))
  return y
 def title(self):
  return (self.q@self.bm25(self.tf+self.titles).T).toarray()
 def tfidf(self,x):
  y=x.copy()
  y.data=(1+np.log(y.data))*self.idf[y.indices]
  return normalize(y)
 def feedback(self):
  # Fixed RM3-style lexical control on a stemmed corpus.
  h=self.tf.copy()
  mask=(self.df<=.1*self.n)&(self.tokens>=2)
  h.data*=mask[h.indices]
  h.eliminate_zeros()
  h=h.multiply((1/np.maximum(1.,length(h)))[:,None]).tocsr()
  best=np.argsort(-self.b,axis=1,kind='stable')[:,:10]
  vals=np.take_along_axis(self.b,best,axis=1)
  weights=softmax(vals.astype('d'),axis=1)
  w=csr_matrix((weights.ravel(),best.ravel(),np.arange(0,best.size+1,10)),shape=self.b.shape)
  expansion=(w@h).tocsr();expansion.sort_indices()
  for i in range(len(self.b)):
   row=expansion.data[expansion.indptr[i]:expansion.indptr[i+1]]
   if len(row)>10:row[np.argsort(-row,kind='stable')[10:]]=0.
   if len(row):row/=max(row.sum(),1.e-10)
  expansion.eliminate_zeros()
  orig=self.q.multiply((1/np.maximum(1.,length(self.q)))[:,None])
  return (.5*((expansion+orig)@self.y.T)).toarray()

def blocks(docs):
 clusters=defaultdict(list)
 keys=[' '.join(re.findall(r'\w+',d.casefold())) for d in docs]
 for i,key in enumerate(keys):clusters[key].append(i)
 return [clusters[key] for key in keys]

def graph(geometry,excluded,k=K):
 """Exact, stable cosine ranking, excluding identical normalized texts."""
 n=geometry.shape[0]
 assert n>k and max(map(len,excluded))<=n-k
 ids=np.empty((n,k),dtype=np.int32)
 for first in range(0,n,128):
  last=min(n,first+128)
  dot=geometry[first:last]@geometry.T
  if issparse(dot):dot=dot.toarray()
  for i in range(first,last):dot[i-first,excluded[i]]=-np.inf
  ids[first:last]=np.argsort(-dot,axis=1,kind='stable')[:,:k]
 return ids

def adjacency(ids,n):
 k=ids.shape[1]
 a=csr_matrix((np.ones(ids.size,dtype=F),ids.ravel(),np.arange(0,ids.size+1,k)),shape=(n,n))
 assert np.all(np.diff(a.indptr)==k)
 return a

def signals(txt,ids,alpha=ALPHA):
 """Sparse calculation of exactly the three ZERO_PROTOCOL term sums.

 For counts of zero the ratio is alpha/(k+alpha). The constant log term is
 included to let a direct independent check compare the sums before Z.
 """
 n,k=ids.shape;assert n==txt.n
 cols=np.unique(txt.q.indices)
 q=txt.q[:,cols].astype('d')
 binary=txt.tf[:,cols].copy()
 binary.data[:]=1.
 a=adjacency(ids,n)
 c=(a@binary).tocsr().astype('d')
 c.sort_indices()
 delta=c.copy()
 delta.data/=alpha*txt.p[cols][c.indices]
 l=delta.copy();l.data=np.log1p(delta.data)
 ratio0=alpha/(k+alpha)
 L=(q@l.T).toarray()+np.log(ratio0)*length(q)[:,None]
 r=ratio0*(1.+delta.data)
 offset=ratio0/(1.+ratio0)
 delta.data=r/(1.+r)-offset
 y=txt.y[:,cols].astype('d')
 b=(q@y.T).toarray()
 extra=(q@y.multiply(delta).T).toarray()
 A=(.5+offset)*b+extra
 anti=2.*b-A
 mean=(a@b.T).T/k
 return A,L,anti,mean

def lexical(txt,raw,excluded,stats):
 start=time.process_time()
 yield 'bm',txt.b,None
 yield 'raw',raw.b,None
 yield 'title',txt.title(),None
 yield 'title_raw',raw.title(),None
 yield 'raw_mix',txt.b,raw.b
 yield 'rm3',txt.feedback(),None
 start=timed(stats,'rm3_plus_title_and_eval',start)
 geometry=txt.tfidf(txt.tf)
 cosine=(txt.tfidf(txt.q)@geometry.T).toarray()
 yield 'cosine',cosine,None
 yield 'cosine_mix',txt.b,cosine
 start=time.process_time()
 ids=graph(geometry,excluded)
 start=timed(stats,'lex_graph',start)
 A,L,anti,mean=signals(txt,ids)
 timed(stats,'lex_signals',start)
 for method,first,second in [('gate',A,L),('agree',txt.b,L),('anti',anti,L),('mean',txt.b,mean)]:
  yield 'lex_'+method,first,second

def old_only(txt,raw,excluded,X,stats):
 start=time.process_time()
 centered=unit(center(X.astype('d')))
 ids=graph(centered,excluded)
 start=timed(stats,'old_graph',start)
 stats['adjacency_bytes_i32']=int(ids.nbytes)
 A,L,anti,mean=signals(txt,ids)
 timed(stats,'old_signals',start)
 yield 'gate',A,L
 yield 'agree',txt.b,L
 yield 'anti',anti,L
 yield 'mean',txt.b,mean
 yield 'gate_only',A,None
 yield 'neighbor_only',L,None
 del A,L,anti,mean
 Ar,Lr,_,_=signals(raw,ids)
 yield 'gate_raw',Ar,Lr
 del Ar,Lr
 # Permute old coordinate rows, then rebuild the graph to remove textual
 # duplicates and self loops on the correct side.
 perm=np.random.default_rng(128351).permutation(len(X))
 A,L,_,_=signals(txt,graph(centered[perm],excluded))
 yield 'permuted',A,L
 del A,L
 order=np.argsort(-txt.b,axis=1,kind='stable')[:,:10]
 yield 'rocchio',txt.b,(X[order].mean(1)-X.mean(0))@X.T
 start=time.process_time()
 x=rms(X.astype('d'));n,d=x.shape
 inv=solve(x,n/d,np.eye(d))
 influence=x@inv
 h=(influence*x).sum(1)
 assert h.min()>=-1.e-8 and h.max()<1
 stats.update(min_leverage=float(h.min()),max_leverage=float(h.max()),sum_leverage=float(h.sum()))
 start=timed(stats,'inverse_and_leverage',start)
 b=Z(txt.b.astype('d'))
 p=(b@influence)@x.T
 loo=(p-h[None,:]*b)/(1.-h[None,:])
 timed(stats,'projection_and_loo',start)
 yield 'projection',txt.b,p
 yield 'loo',txt.b,loo
