"""Methods taking two matrices only, shared by weak-spectrum replication studies."""
import numpy as np
from channel_anchor import Solver,zscore
import covariance as c
def weak_features(K):
 vals,U=np.linalg.eigh(K.astype('d'))
 q,r=U[:,0],U[:,1]
 return vals,dict(null=abs(q),second=abs(r),weak2=np.linalg.norm(U[:,:2],axis=1)),q
def weak_maps(K,H,full=True):
 assert K.shape==H.shape and K.shape[0]==K.shape[1]
 a,x,u=weak_features(K)
 b,y,v=weak_features(H)
 solver=Solver(K,H)
 maps={'mid':solver.prior(0.)}
 for key in ('null','second','weak2') if full else ('weak2',):
  L=-2*(zscore(x[key])[:,None]-zscore(y[key])[None,:])**2
  maps[key]=solver.prior(L)
 return maps,((a,x,u),(b,y,v))
def diagnostics(aux,p):
 (a,x,u),(b,y,v)=aux
 out={}
 for name,d in [('source',a),('target',b)]:
  for i in range(3):out[f'{name}_e{i+1}']=float(d[i])
  out[name+'_gap']=float(d[2]-d[1])
  out[name+'_negative']=int(sum(d<0))
 inv=np.argsort(p)
 for k in x:out['corr_'+k]=float(np.corrcoef(x[k],y[k][inv])[0,1])
 return out
