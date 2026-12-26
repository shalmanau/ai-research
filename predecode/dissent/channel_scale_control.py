"""Measure cancellation that remains after accounting for the overall norm of a donor."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from channel_lineage import MULTI,pack
import time
OUT=Path('results/channel_scale_control');OUT.mkdir(exist_ok=True,parents=True)
def cases(dest,A,weights,perm):
 start=time.process_time()
 src=pack(dest,True)
 R=src['residual'].astype('d')
 X=R@A;X-=X.mean(0)
 for first,a in weights.items():
  file=OUT/f'{dest}_{first}.npz'
  if file.exists():continue
  bank=[weights[tag]['V'].T@A for tag in MULTI]
  if first=='e5m':bank.extend([bank[0][q] for q in perm])
  tail=np.column_stack(bank)
  # The second-map bias is a common shift at every token under fixed projections
  # and vanishes on centering. Multiplying only the two projected output columns
  # avoids recomputing the rest of each block for all 32 controls.
  pred=np.empty((len(R),tail.shape[1]))
  W=a['W'].astype('d')
  for i in range(0,len(R),512):
   z=R[i:i+512]@W.T+a['b']
   pred[i:i+512]=(z*ndtr(z))@tail
  pred-=pred.mean(0)
  XX=X.T@X/len(R)
  ZZ=[];XZ=[]
  for Z in np.hsplit(pred,len(bank)):
   ZZ.append(Z.T@Z/len(R));XZ.append(X.T@Z/len(R))
  np.savez_compressed(file,ids=src['idx'],length=src['length'],xx=XX,zz=np.stack(ZZ),xz=np.stack(XZ))
  print(dest,first,len(bank),round(time.process_time()-start,1),flush=True)
def main():
 with np.load('results/channel_lineage/e5m.npz') as z:A=z['A_mean']
 assert A.shape==(384,2) and np.allclose(A.T@A,np.eye(2))
 rng=np.random.default_rng(850149)
 perm=np.stack([rng.permutation(1536) for _ in range(32)])
 np.savez_compressed(OUT/'permutations.npz',p=perm.astype('int16'))
 weights={q:pack(q) for q in MULTI}
 for tag in MULTI:cases(tag,A,weights,perm)
if __name__=='__main__':main()
