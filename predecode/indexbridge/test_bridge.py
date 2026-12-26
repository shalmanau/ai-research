"""Small algebra and integration checks. All data are generated locally."""
import tempfile
from pathlib import Path
import numpy as np
from bridge import unit,QueryPrior,select,Z,mixture_tmc,bm25
from judge import PART,Judgments
from experiment import Trial,paired,common

def test_bm25():
 d=['apple apple berry','berry pear','berry','pear apple pear']
 q=['apple','berry berry','berry pear','absent']
 s=bm25(d,q)
 for j,doc in enumerate(d):
  for i,text in enumerate(q):
   want=0.
   for word in text.split():
    df=sum(word in z.split() for z in d)
    f=doc.split().count(word)
    want+=np.log(5/(df+.5))*2.2*f/(f+1.2*(.25+.75*len(doc.split())/2.25))
   np.testing.assert_allclose(s[i,j],want,atol=2.e-6)
def test_system():
 r=np.random.default_rng(550)
 n,d,p=420,24,PART+35
 docs=unit(r.standard_normal((n,d)).astype('f'))
 new=unit(r.standard_normal((n,d)).astype('f'))
 oldq=unit(r.standard_normal((p,d)).astype('f'))
 q=unit(r.standard_normal((p,d)).astype('f'))
 b=r.integers(0,5,(p,n)).astype('f')
 a=select(docs,10,444091);aa=select(docs,10,444091,True)
 assert a[0]==aa[0] and len(aa)==len(a)==42
 for j in range(1,len(aa)):
  assert aa[j]==np.argmin(np.max(docs@docs[aa[:j]].T,axis=1))
 z=QueryPrior(docs,b);fit=z.support(a,new[a],q)
 for l,h in [(1.,1.),(.1,10.),(10.,.1)]:
  base,cold,posterior=fit.old_queries(l,h)
  X=z.X.astype('d');U=fit.U.astype('d')
  old=np.linalg.solve(X.T@X+np.eye(d)*l*n/d,X.T@Z(b).T)
  assert np.max(abs(old.T-base))<2.e-5
  jac=U.T@U+np.eye(d)*h*len(a)/d
  alt=np.linalg.solve(jac,U.T@fit.t.T+h*len(a)/d*old)
  assert np.max(abs(alt.T-posterior))<2.e-5
  np.testing.assert_allclose(fit.scores(l,h)[2],posterior@z.X.T,atol=1.e-6)
 second=new.copy();unpaid=np.ones(n,dtype='bool');unpaid[a]=False
 second[unpaid]=r.standard_normal(second[unpaid].shape)
 np.testing.assert_array_equal(z.support(a,second[a],q).scores()[2],fit.scores()[2])
 candidates=[str(j) for j in range(n)]
 g=[{str(j):int(v) for j,v in zip(r.permutation(n)[:6],r.integers(1,4,size=6))} for _ in range(p)]
 judge=Judgments(candidates,g)
 for k in (10,100):
  assert np.array_equal(judge.top(b,k),np.argsort(-b,kind='stable')[:,:k])
 scores,ids=judge.test(b)
 for i,x in enumerate(g[PART:]):
  rank=sorted(range(n),key=lambda j:-b[i+PART,j])
  assert list(ids[i])==rank[:10]
  val=lambda seq:sum(s/np.log2(2+j) for j,s in enumerate(seq[:10]))
  truth=[x.get(str(j),0) for j in rank[:100]]
  good=np.flatnonzero(truth[:10])
  expected=val(truth)/val(sorted(x.values(),reverse=True)),np.count_nonzero(truth)/len(x),1/(1+good[0]) if len(good) else 0
  np.testing.assert_allclose(expected,scores[:,i])
 # Equal partitions with the same score histograms up to a known affine map.
 m=r.standard_normal((p,144)).astype('f')
 h=mixture_tmc(np.hstack((m,m)),(m-3.)/2.,np.arange(144))
 np.testing.assert_allclose(h[:,:144],m,atol=1.e-5)
 with tempfile.TemporaryDirectory(dir='.') as tmp:
  common(Trial(Path(tmp),'s',judge,'all',b),z,q,oldq,new,b)
  paired(Trial(Path(tmp),'s',judge,'u10a',b),z,q,a,new[a],np.ones(n,dtype=int))
  for f in Path(tmp).glob('*.npz'):
   with np.load(f) as data:
    assert data['metrics'].shape==(len(data['names']),3,p-PART)
    assert data['top10'].shape==(len(data['names']),p-PART,10)
 print('BM25, FPS, shifted ridge, unavailable embeddings, stable ties, metrics, TMC and output audit passed.')
if __name__=='__main__':test_bm25();test_system()
