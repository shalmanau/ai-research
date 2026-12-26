"""Partial schema matching. This file may be run only on the two designated dev languages."""
from channels import *
from channel_anchor import zscore
DEV_LANGS=('ru','ko')
HELD_LANGS=tuple(l for l in LANGS if l not in DEV_LANGS)
WIDTHS=(320,256,192)
PURE=('raw','mid','fine','coarse')
RANKED=('rank_mid','rank_coarse')
ALL=PURE+RANKED+('mean_mid',)
def select(X):
 return np.argsort(-X.var(0),kind='stable')
def rank_cost(order,k):
 i=np.argsort(order)
 return (-.5*((i[:,None]-np.arange(k)[None,:])/(.2*D))**2).astype('f')
def mean_cost(X,Z):
 return -2*(zscore(X.mean(0))[:,None]-zscore(Z.mean(0))[None,:])**2
def project(U):
 n,k=U.shape
 assert n>=k
 padded=np.zeros((n,n),'f');padded[:,:k]=U
 return c.sink(padded)[:,:k]
class Partial:
 def __init__(self,K,H):
  self.k=len(H)
  assert len(K)==D and self.k<=D
  A=list(c.channels(K));B=list(c.channels(H))
  self.A=[c.standardize(x) for x in A]
  self.B=[c.standardize(x) for x in B]
  self.S=c.seeds(A,B)
  self.S.append(c.unit(sum(self.S)))
 def infer(self,mode,L=None):
  i=PURE.index(mode.split('_')[-1])
  if mode in PURE:assert L is None
  if L is None:L=0.
  A=self.A;B=self.B;V=self.S[i]
  assert V.shape==(D,self.k)
  P=project(V+L)
  indices=c.mapping(P.T)
  assert len(indices)==self.k
  for step in range(20):
   if i==3:q=0 if step<4 else 1 if step<10 else 2
   else:q=i
   U=c.normscore(A[q]@P@B[q].T)
   P=project(min(4,2+step*.5)*(U+.42*V)+L)
  return c.mapping(P.T),indices
def train_case(e,l):
 X=e['en_dose'];Y=e[l+'_train']
 assert X.shape==Y.shape==(1536,D)
 assert not set(e['en_dose_ids'])&set(e[l+'_train_ids'])
 return X,Y
def development():
 rows=[]
 with np.load('../data/e5/massive_e5.npz') as e:
  for l in DEV_LANGS:
   X,Y=train_case(e,l);K=c.corr(X)
   for k in WIDTHS:
    truth=select(Y)[:k]
    V=Y[:,truth].copy()
    bank=Partial(K,c.corr(V))
    rank=rank_cost(select(X),k)
    for m in ALL:
     prior=None if m in PURE else rank if m in RANKED else mean_cost(X,V)
     pi,init=bank.infer(m,prior)
     rows.append(dict(language=l,width=k,method=m,initial=int(sum(init==truth)),hits=int(sum(pi==truth)),support=len(set(pi)&set(truth)),by_rank=int(sum(select(X)[:k]==truth))))
     print(rows[-1],flush=True)
     dump('compress_dev',rows)
if __name__=='__main__':development()
