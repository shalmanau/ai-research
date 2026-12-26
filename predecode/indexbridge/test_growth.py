"""Small algebra and independence checks, without text, model calls, or weights."""
import numpy as np
from growth import components,new_rows,LexicalFit,release,METHODS
from compression import scalar
from bridge import unit,Z
def run():
 groups=components([['A','B','B','C',''],['F','F','G','','']])
 assert groups[0]==groups[1]==groups[2] and groups[3]!=groups[4]
 rng=np.random.default_rng(99837)
 n=89
 mask=new_rows(np.arange(n),20,184701)
 gram=unit(rng.normal(size=(n,37)))
 gram=gram@gram.T
 o=np.flatnonzero(~mask);a=np.flatnonzero(mask)
 k=gram+.1*np.eye(n)
 decoder=LexicalFit(gram,mask)
 table=scalar(rng.normal(size=(len(o),128)),4)
 options,tau,extra=decoder.complete(table)
 F=table.read()
 # Independent implementation. Inverse appears only in this small test.
 C=np.linalg.inv(k[np.ix_(o,o)])
 B=k[np.ix_(a,o)]
 y=np.zeros((n,128))
 y[o]=F
 y[a]=B@C@F
 S=k[np.ix_(a,a)]-B@C@B.T
 assert np.linalg.eigvalsh(S).min()>.0999
 alpha=np.trace(F.T@C@F)/len(o)
 assert abs(tau-alpha)<1.e-9
 expected=y@y.T
 expected[np.ix_(a,a)]+=alpha*S
 b=Z(rng.normal(size=(5,n)))
 pred=dict(decoder.outputs(b,options,tau))
 assert set(pred)==set(METHODS)
 def close(a,b):assert np.max(abs(a-b))<1.e-8
 close(pred['complete'],b@expected)
 close(pred['diag']+pred['off']-pred['mean'],pred['complete'])
 close(pred['mean'][:,o],pred['complete'][:,o])
 close(pred['zero'][:,a],np.zeros((len(b),len(a))))
 # Verify no actual future dense vectors enter the release.
 data=unit(rng.normal(size=(n,384)))
 one=release(data[o]).payload
 data[a]=np.nan
 two=release(data[o]).payload
 assert one==two
 # Arbitrary row order does not change the main estimate.
 order=rng.permutation(n)
 shuf=LexicalFit(gram[np.ix_(order,order)],mask[order])
 permutation=np.array([np.where(o==i)[0][0] for i in order[shuf.old]])
 new,variance,_=shuf.complete(scalar(rng.normal(size=F.shape),4)) # smoke
 class Payload:
  def read(self):return F[permutation]
 changed,variance,_=shuf.complete(Payload())
 out=dict(shuf.outputs(b[:,order],changed,variance))
 close(out['complete'],pred['complete'][:,order])
 print('Growth kernel, permutation, masking, correction and grouped splits passed.')
if __name__=='__main__':run()
