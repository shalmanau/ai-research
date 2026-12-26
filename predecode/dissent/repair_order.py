"""Align two feature-correlation matrices with no paired examples or model weights.

The returned order indexes columns of observations on the second side.
For a row-major target batch, corrected = target[:, result['order']].
Works only if a shared feature identity and a stable one-to-one order exist.
The consistency test is a heuristic. Never treat it as a correctness guarantee.
"""
from pathlib import Path
import argparse,json
import numpy as np
import covariance as c
BASIC=('coarse','raw','mid','fine')
OPTIONS=BASIC+('joint','selector','weak2','ratios')
def correlations(X):
 """Run on a single side. Rows are observations, columns are channels."""
 X=np.asarray(X,dtype=np.float32)
 if X.ndim!=2 or len(X)<2 or not np.isfinite(X).all():
  raise ValueError('Expected a finite observations-by-features matrix')
 if np.min(np.linalg.norm(X-X.mean(0),axis=0))<=1.e-6:
  raise ValueError('A constant or nearly zero-variance feature has undefined correlation')
 return c.corr(X)
def validate(K):
 K=np.asarray(K,dtype=np.float32)
 if K.ndim!=2 or K.shape[0]!=K.shape[1] or len(K)<32:
  raise ValueError('Expected a square correlation matrix of at least 32 dimensions')
 if not np.isfinite(K).all() or not np.allclose(K,K.T,atol=2.e-5) or not np.allclose(K.diagonal(),1.,atol=2.e-5):
  raise ValueError('Expected finite symmetric matrices with diagonal one')
 if np.linalg.eigvalsh(K.astype('d'))[0]<-.005:
  raise ValueError('The input has a significant negative eigenvalue')
 return K
def inspect(A,B,p):
 n=len(p)
 if not np.array_equal(np.sort(p),np.arange(n)):
  raise ValueError('Candidate should be a permutation')
 fit=0.
 for j,(X,U) in enumerate(zip(A,B)):
  Y=U[np.ix_(p,p)]
  fit+=np.sum(X*Y,dtype='d')/(3*n)
  if j==1:
   S=X@Y.T
   r=c.mapping(S);diagonal=S.diagonal().copy()
   gain=np.sum(S[np.arange(n),r]-diagonal,dtype='d')
   np.fill_diagonal(S,-np.inf)
   gaps=diagonal-S.max(1)
   better=int((gaps<=0).sum())
 return dict(passes_assignment=bool(np.array_equal(r,np.arange(n))),changed_rows=int(sum(r!=np.arange(n))),assignment_gain=float(gain),row_conflicts=better,min_row_margin=float(gaps.min()),fit=float(fit))
def weak_prior(K):
 """Length of each row in the two-dimensional bottom eigenspace."""
 e,U=np.linalg.eigh(K.astype('d'))
 x=np.linalg.norm(U[:,:2],axis=1)
 z=((x-x.mean())/x.std().clip(min=1e-8)).clip(-4,4).astype('f')
 return z,float(e[2]-e[1])
def ratio_prior(K):
 """Two weak directions scaled by the magnitude of the weakest direction."""
 e,U=np.linalg.eigh(K.astype('d'))
 features=[]
 for i in [1,2]:
  x=abs(U[:,i]/abs(U[:,0]).clip(min=1.e-6))
  features.append(((x-x.mean())/x.std().clip(min=1e-8)).clip(-4,4).astype('f'))
 return np.stack(features),float(min(np.diff(e[:4])))
def weak_order(K,H,A,B,mode):
 if mode=='ratios':
  x,left=ratio_prior(K)
  y,right=ratio_prior(H)
  penalty=-8*np.sum((x[:,:,None]-y[:,None,:])**2,axis=0)
 else:
  x,left=weak_prior(K)
  y,right=weak_prior(H)
  penalty=-2*(x[:,None]-y[None,:])**2
 a=list(c.channels(K,(2.,)))[1]
 b=list(c.channels(H,(2.,)))[1]
 v=c.seeds([a],[b])[0]
 soft=c.sink(v+penalty)
 for i in range(20):
  graph=c.normscore(A[1]@soft@B[1].T)
  soft=c.sink((graph+.42*v)*min(4,2+i*.5)+penalty)
 return c.mapping(soft),dict(source_gap=left,target_gap=right)
def align(source,target,mode='fine'):
 """Predict the target column for each source coordinate from K and H only."""
 K=validate(source);H=validate(target)
 if K.shape!=H.shape:raise ValueError('Both correlation matrices must have the same size')
 if mode not in OPTIONS:raise ValueError('Unknown solver')
 A=[c.standardize(x) for x in c.channels(K)]
 B=[c.standardize(x) for x in c.channels(H)]
 if mode in ('weak2','ratios'):
  order,gaps=weak_order(K,H,A,B,mode)
  return dict(order=order,mode=mode,**gaps,**inspect(A,B,order))
 proposals={}
 for method in BASIC if mode=='selector' else (mode,):
  _,soft=next(c.algo(K,H,method,steps=20))
  order=c.mapping(soft)
  proposals[method]=dict(order=order,mode=method,**inspect(A,B,order))
 return max(proposals.values(),key=lambda d:d['fit'])
def main():
 parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
 parser.add_argument('input',type=Path,help='NPZ archive with only source and target matrices')
 parser.add_argument('output',type=Path,help='New NPZ file to store the order and diagnostics')
 parser.add_argument('--mode',choices=OPTIONS,default='fine')
 args=parser.parse_args()
 with np.load(args.input,allow_pickle=False) as z:
  if set(z.files)!={'source','target'}:parser.error('Provide only source and target')
  result=align(z['source'],z['target'],args.mode)
 with args.output.open('xb') as f:np.savez(f,**result)
 print(json.dumps({k:v for k,v in result.items() if k!='order'},indent=2))
 print('Target feature count',len(result['order']))
 if not result['passes_assignment']:print('WARNING. Candidate failed the consistency check.')
if __name__=='__main__':main()
