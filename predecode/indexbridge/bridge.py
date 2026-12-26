"""One query vector for an old dense index. No old-model query calls."""
from collections import Counter
import re
import numpy as np
from scipy.linalg import cho_factor,cho_solve,svd
from scipy.sparse import csr_matrix
F=np.float32
FACTORS=(.1,1.,10.)
def bm25(docs,queries,k1=1.2,b=.75,lemma=None):
 """Lucene-style positive idf. Sum over query occurrences. Unicode word tokens."""
 def split(s):
  words=re.findall(r'\w+',s.casefold())
  if lemma is None:return words
  return [lemma(x) for x in words]
 n=len(docs)
 vocabulary={}
 def matrix(items,train):
  rows=[];cols=[];vals=[]
  for i,s in enumerate(items):
   for t,count in Counter(split(s)).items():
    j=vocabulary.setdefault(t,len(vocabulary)) if train else vocabulary.get(t)
    if j is not None:rows.append(i);cols.append(j);vals.append(count)
  return csr_matrix((vals,(rows,cols)),shape=(len(items),len(vocabulary)),dtype=F)
 X=matrix(docs,True);Q=matrix(queries,False)
 length=np.asarray(X.sum(axis=1)).ravel()
 df=np.bincount(X.indices,minlength=X.shape[1])
 idf=np.log((n+1)/(df+.5)).astype(F)
 scale=k1*((1-b)+b*length/max(length.mean(),1.))
 data=X.data
 X.data=idf[X.indices]*(k1+1)*data/(data+np.repeat(scale,np.diff(X.indptr)))
 return (Q@X.T).toarray()
def center(x):
 return x-x.mean(0,keepdims=True)
def rms(x):
 z=center(x)
 scale=np.sqrt(np.mean(np.sum(z*z,axis=1)))
 return z/max(F(scale),F(1.e-7))
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-8)
def Z(x):
 z=x-x.mean(1,keepdims=True)
 return z/np.maximum(np.std(x,axis=1,keepdims=True),1.e-7)
def rr(x):
 order=np.argsort(-x,axis=1,kind='stable')
 inv=np.empty(order.shape,dtype=F)
 inv[np.arange(len(x))[:,None],order]=1./(61+np.arange(x.shape[1]))[None,:]
 return inv
def solve(a,penalty,b):
 """Right multiply by the inverse of A.T @ A + penalty * identity."""
 h=a.T@a
 h[np.diag_indices_from(h)]+=penalty
 return cho_solve(cho_factor(h),b.T).T
def select(X,pct,seed,fps=False):
 n=len(X);m=int(np.ceil(n*pct/100))
 ids=np.random.default_rng(seed).permutation(n)
 if not fps:return ids[:m]
 used=np.zeros(n,dtype=bool);best=np.full(n,-np.inf,dtype=F)
 chosen=np.empty(m,dtype='i4')
 for i in range(m):
  j=ids[0] if not i else int(np.argmin(best))
  chosen[i]=j;used[j]=True
  best=np.maximum(best,X@X[j]);best[used]=np.inf
 assert len(set(chosen))==m
 return chosen
def mixture_tmc(previous,updated,ids,start=96):
 """PoTAS TMC inference, eq. 4–7, beta=.75, k=20, k'=50.
 Tails include current query. Statistics restart before the held-out queries.
 Scores after calibration are on the previous scale. The input older scores
 come from a projected query, not from either original encoder's query service.
 """
 result=previous.copy()
 total=previous.shape[1]
 remain=np.setdiff1d(np.arange(total),ids)
 for sl in (slice(0,start),slice(start,None)):
  a=previous[sl][:,remain].astype('d')
  b=updated[sl].astype('d')
  if not len(a):continue
  def moments(z):
   frac=z.shape[1]/total
   k=max(2,round(frac*20));kk=max(2,round(frac*50))
   q=np.partition(z,(-k,-kk),axis=1)
   den=np.arange(1,len(q)+1)*k
   mean=np.cumsum(q[:,-k:].sum(1))/den
   sq=np.cumsum((q[:,-k:]**2).sum(1))/den
   sd=np.sqrt(np.maximum(sq-mean*mean,1.e-12))
   return mean,sd,q[:,-kk:].mean(1)
  ua,sa,va=moments(a);ub,sb,vb=moments(b)
  scale=sa/sb
  shift=.75*(va-scale*vb)+.25*(ua-scale*ub)
  result[sl,ids]=scale[:,None]*b+shift[:,None]
 return result
class QueryPrior:
 def __init__(self,old,bm):
  self.old=old;self.X=rms(old);self.b=Z(bm)
  self.n,self.d=old.shape
  self.left=self.b@self.X
  self.neighbors=np.argsort(-bm,axis=1,kind='stable')[:,:10]
  self.rocchio=old[self.neighbors].mean(1)
  self.z0={l:solve(self.X,l*self.n/self.d,self.left) for l in FACTORS}
 def sparse_projection(self):
  return self.z0[1.]@self.X.T
 def support(self,anchors,target,queries):
  return AnchorFit(self,anchors,target,queries)
class AnchorFit:
 """Only pass re-encoded document vectors for the selected anchors."""
 def __init__(self,prior,anchors,target,queries):
  self.prior=prior;self.a=anchors;self.y=target;self.q=queries
  self.X=prior.X;self.old=prior.old;self.V=prior.old[anchors]
  assert len(target)==len(anchors)==len(set(anchors)) and len(queries)==len(prior.b)
  self.U=center(self.X[anchors]);self.m=len(anchors)
  self.S=queries@target.T;self.t=Z(self.S)
  self.cross=self.t@self.U
  self.inv={}
  for h in FACTORS:
   lam=h*self.m/prior.d
   self.inv[h]=solve(self.U,lam,np.eye(prior.d,dtype=F))
 def old_queries(self,l=1.,h=1.,rows=slice(None)):
  z0=self.prior.z0[l][rows]
  correction=self.cross[rows]@self.inv[h]
  residual=(h*self.m/self.prior.d)*(z0@self.inv[h])
  return z0,correction,residual+correction
 def scores(self,l=1.,h=1.,rows=slice(None)):
  return tuple(q@self.X.T for q in self.old_queries(l,h,rows))
 def corrupt(self):
  # Preserve true documents, model marginals, and lexical prior, decouple pairs.
  perm=np.random.default_rng(374173).permutation(self.m)
  z=(self.t[:,perm]@self.U+(self.m/self.prior.d)*self.prior.z0[1.])@self.inv[1.]
  return z@self.X.T
 def procrustes(self,centered=False):
  source=center(self.y) if centered else self.y
  dest=center(self.V) if centered else self.V
  u,_,v=svd(source.T@dest,full_matrices=False)
  q=self.q-self.y.mean(0) if centered else self.q
  q=q@(u@v)
  return q@self.old.T
 def direct(self,centered=False,l=1.,rows=slice(None)):
  src=rms(self.y) if centered else self.y
  dst=center(self.V) if centered else self.V
  w=solve(src,l*self.m/src.shape[1],(src.T@dst).T).T
  q=self.q[rows]
  if centered:q=q-self.y.mean(0)
  return (q@w)@self.old.T
 def closest(self,k=10):
  # Neighbor graph of stored documents. Distinct from a query-dependent reranker.
  dots=self.old@self.V.T
  nb=np.argpartition(-dots,kth=k-1,axis=1)[:,:k]
  W=csr_matrix((np.full(len(nb)*k,1./k,dtype=F),nb.ravel(),np.arange(0,nb.size+1,k)),shape=dots.shape)
  return (W@self.t.T).T
