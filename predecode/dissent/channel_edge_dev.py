"""Small-calibration hypotheses. Dev only RU and KO. No classifier, labels or test queries."""
from channels import *
from collections import defaultdict
DEV=('ru','ko')
REGIMES=('small','noise')
TRIALS=('joint','common_mid','half','likelihood','asym','reverse','contrast','orthogonal','pair_energy','mixed_edge','pair_seed')
def whiten(a):
 # Gram-Schmidt on aligned spectral edge views, within each language.
 z=[]
 for M in a:
  q=M.copy()
  for w in z:q-=np.sum(q*w,dtype='d')/np.sum(w*w,dtype='d')*w
  z.append(q)
 return [c.standardize(q) for q in z]
def pairwise(z,kind='energy'):
 if kind=='energy':return c.standardize(z[0]*z[1])
 if kind=='cross':return c.standardize(z[1]*z[2])
 if kind=='mixed':return c.standardize(z[1]*np.sqrt(abs(z[0]*z[2])))
 if kind=='contrast':
  q=z[1]-(z[1]*z[0]).sum(dtype='d')/(z[0]*z[0]).sum(dtype='d')*z[0]
  return c.standardize(q)
 raise ValueError(kind)
class Bank:
 def __init__(self,K,H):
  self.K,self.H=K,H
  self.left=list(c.channels(K));self.right=list(c.channels(H))
  self.S=c.seeds(self.left,self.right)
  self.v=c.unit(sum(self.S))
  self.A=[c.standardize(u) for u in self.left];self.B=[c.standardize(u) for u in self.right]
 def inputs(self,key):
  a,b=self.A,self.B;v=self.v
  if key=='joint':return list(zip(a,b)),v
  if key=='common_mid':return [(a[1],b[1])],v
  if key=='half':
   f=lambda k:c.standardize(list(c.channels(k,(.55,)))[1])
   return [(f(self.K),f(self.H))],v
  if key=='likelihood':return [(a[2],b[0])],v
  if key=='asym':return [(a[2],b[1])],v
  if key=='reverse':return [(a[1],b[2])],v
  if key=='contrast':return [(pairwise(a,'contrast'),pairwise(b,'contrast'))],v
  if key=='orthogonal':return list(zip(whiten(a),whiten(b))),v
  if key in ('pair_energy','pair_seed'):
   p,q=pairwise(a),pairwise(b);u,w=pairwise(a,'cross'),pairwise(b,'cross')
   if key=='pair_seed':
    # More informative prior using both signed and squared relationships.
    extra=c.seeds([p,u],[q,w])
    v=c.unit(sum(self.S)+sum(extra))
   return [(a[1],b[1]),(p,q),(u,w)],v
  if key=='mixed_edge':return [(a[1],b[1]),(pairwise(a,'mixed'),pairwise(b,'mixed'))],v
  raise ValueError(key)
 def solve(self,key):
  channels,v=self.inputs(key)
  p=c.sink(v)
  yield 0,p
  for i in range(20):
   u=sum(c.normscore(A@p@B.T) for A,B in channels)/len(channels)
   p=c.sink((u+.42*v)*min(4,2+i*.5))
   if i in (0,3,7,13,19):yield i+1,p
 def final(self,key):
  return c.mapping(list(self.solve(key))[-1][1])
def dev_one(e,l,r,rows):
 assert l in DEV and r in REGIMES
 X,U,*_,perm,meta=matching_inputs(e,l,r)
 bank=Bank(c.corr(X),c.corr(U))
 for mode in TRIALS:
  start=time.process_time()
  trace=[(i,int((perm[c.mapping(p)]==np.arange(D)).sum())) for i,p in bank.solve(mode)]
  row=dict(language=l,condition=r,method=mode,**{'step'+str(i):q for i,q in trace},seconds=time.process_time()-start)
  rows.append(row)
  print(l,r,mode,trace,'sec',round(row['seconds'],2),flush=True)
  dump('channel_edge_dev',rows)
if __name__=='__main__':
 rows=[]
 with np.load('../data/e5/massive_e5.npz') as e:
  for cond in REGIMES:
   for l in DEV:dev_one(e,l,cond,rows)
 for m in TRIALS:
  group=[r for r in rows if r['method']==m]
  print(m,{c:sum(z['step20'] for z in group if z['condition']==c) for c in REGIMES},flush=True)
