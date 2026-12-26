"""Small controlled histories. No experimental outputs or caches are read."""
import numpy as np
from bridge import unit,QueryPrior
from online import MODES,stream,Refresh,Service
from joint import acquisition

def check():
 r=np.random.default_rng(1089);n,d,q=511,38,77;m0,m1=11,52
 old=unit(r.standard_normal((n,d)).astype('f'))
 new=unit(r.standard_normal((n,d)).astype('f'))
 queries=unit(r.standard_normal((q,d)).astype('f'))
 b=r.standard_normal((q,n)).astype('f')
 a=r.permutation(q);choose=r.permutation(n)
 prior=QueryPrior(old,b)
 for mode in MODES:
  p=prior if mode!='no_old' else None
  scores,pre,trace=stream(mode,new,p,queries,prior.b,a,choose,m0,m1)
  assert len(set(trace['ids']))==m1 and np.isfinite(scores).all()
  ids=trace['ids'][:trace['spent'][q//2-1]]
  # Change every future question and every as-yet-unseen document.
  later=new.copy();future=np.ones(n,dtype='bool');future[ids]=False
  later[future]=unit(r.standard_normal((future.sum(),d))).astype('f')
  q2=queries.copy();q2[a[q//2:]]=unit(r.standard_normal((q-q//2,d))).astype('f')
  s2,unused,trace2=stream(mode,later,p,q2,prior.b,a,choose,m0,m1)
  assert np.array_equal(scores[a[:q//2]],s2[a[:q//2]])
  assert np.array_equal(trace2['ids'][:len(ids)],ids)
  if mode=='risk':assert np.array_equal(pre[a[0]],scores[a[0]])
 engine=Refresh('joint',Service(new),choose,m0,m1,prior.X)
 error=0.
 for ix in a[:m1-m0]:
  question=queries[ix].astype('d');z=prior.z0[1.][ix];v=prior.b[ix].astype('d')
  score=engine.rank(question,v,z)
  i,h=acquisition(score,engine.owned,engine.X,engine.C)
  vec=engine.C@engine.X[i]
  coeff=engine.X@vec
  coeff[i]+=1.
  coeff/=1.+engine.X[i]@vec
  coeff[engine.owned]=0.
  engine.pay(i)
  actual=engine.rank(question,v,z)
  assert h>=0
  projected=score+(actual[i]-score[i])*coeff
  error=max(error,np.max(abs(projected-actual)))
  # Independent normal equations.
  ids=engine.indices[:engine.count];A=engine.X[ids]
  t=new[ids].astype('d')@question;t=(t-t[:m0].mean())/t[:m0].std()
  fit=np.linalg.solve(A.T@A+np.eye(d)*engine.rho,A.T@t+engine.rho*z.astype('d'))
  raw=engine.X@fit;raw[ids]=t
  assert abs(raw+v-actual).max()<2.e-6
 engine.finish()
 print('Checked all online modes for future leakage and',m1-m0,'joint acquisitions. Maximum influence error',error)
 assert error<1.e-8
if __name__=='__main__':check()
