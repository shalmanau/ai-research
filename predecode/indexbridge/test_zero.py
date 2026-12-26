"""Small deterministic tests prior to the first no-service retrieval run."""
import numpy as np
from zero import Text,signals,graph,blocks,old_only,lexical
from bridge import bm25,unit,center,Z
from zero_run import Scores
from judge import Judgments
from scipy.sparse import csr_matrix
def independent(x,ids):
 n,k=ids.shape
 a=np.zeros_like(x.b,dtype='d')
 l=a.copy()
 b=x.y.toarray().astype('d')
 binary=(x.tf.toarray()>0).astype('d')
 for i in range(len(x.b)):
  q=x.q.getrow(i).toarray()[0]
  for j in range(n):
   r=(binary[ids[j]].sum(0)+4*x.p)/((k+4)*x.p)
   l[i,j]=q@np.log(r)
   a[i,j]=q@(b[j]*(.5+r/(1.+r)))
 return a,l
def run():
 docs=['Run rapidly alpha %s'%(i%7) if i%2 else 'Beta gamma gamma %s'%i for i in range(144)]
 docs[:3]=['Delta one zero','delta, ONE  ZERO','gamma delta gamma']
 queries=['rapidly running', 'gamma gamma gamma', 'delta gamma', 'zero beta run', 'unrelated']*21
 titles=['beta' if not i%2 and i else 'delta' for i in range(len(docs))]
 raw=Text(docs,queries,False,titles);txt=Text(docs,queries,True,titles)
 assert txt.transform('running')=='run'
 assert txt.vocab.get('run') is not None
 assert np.max(abs(txt.b-bm25(docs,queries,lemma=txt.transform)))<5.e-6
 excluded=blocks(docs)
 assert excluded[0]==[0,1] and excluded[1]==[0,1]
 z=np.random.default_rng(5503).normal(size=(len(docs),24))
 x=unit(center(z))
 for features in (x,csr_matrix(x)):
  ids=graph(features,excluded)
  for i,neighbors in enumerate(ids):
   assert not (set(neighbors)&set(excluded[i]))
   expect=sorted(set(range(len(docs)))-set(excluded[i]),key=lambda j:-x[i]@x[j])[:32]
   assert np.array_equal(neighbors,expect)
 ids=graph(x,excluded)
 A,L,anti,mean=signals(txt,ids)
 Ae,Le=independent(txt,ids)
 assert np.max(abs(A-Ae))<1.e-10 and np.max(abs(L-Le))<1.e-10
 assert np.max(abs(A+anti-2*txt.b))<2.e-6
 assert np.max(abs(mean-txt.b[:,ids].astype('d').mean(2)))<1.e-6
 # Removing a row entirely agrees with the leverage expression for fixed X,b.
 info={}
 views={k:(a,b) for k,a,b in old_only(txt,raw,excluded,unit(z),info)}
 from bridge import rms
 X=rms(unit(z));n,d=X.shape
 b=Z(txt.b.astype('d'))
 for i in (0,7,92):
  keep=np.arange(n)!=i
  w=np.linalg.solve(X[keep].T@X[keep]+n/d*np.eye(d),X[keep].T@b[:,keep].T)
  assert np.max(abs(views['loo'][1][:,i]-X[i]@w))<1.e-10
 j=Judgments(list(range(n)),[{i%n:1} for i in range(len(queries))])
 y=Scores(j)
 y.measures(lexical(txt,raw,excluded,{}))
 y.measures(old_only(txt,raw,excluded,unit(z),{}))
 assert len(y.rows)>25
 print('zero-service checks pass',len(y.rows),'methods')
if __name__=='__main__':run()
