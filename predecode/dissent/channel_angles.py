"""Direct F32→F16 perturbation of the projected spaces and descriptors, after matching."""
from pathlib import Path
import numpy as np
from moment_order import orient,relative_features
from channel_wire import encode,decode
import csv

def compare(file):
 with np.load(file) as s:
  a=s['f32'].tobytes();b=s['f16'].tobytes()
  n=len(s['rows'])
 A,B=decode(a,'f32'),decode(b,'f16')
 assert encode(A,'f16')==b
 w,U=np.linalg.eigh(A.astype('d'))
 z,V=np.linalg.eigh(B.astype('d'))
 data=dict(language=file.stem.removesuffix('_main'),n=n)
 for k in range(1,7):
  x=U[:,:k];y=V[:,:k]
  c=np.linalg.svd(x.T@y,compute_uv=False)
  theta=np.arccos(c.min().clip(0,1))
  diff=np.linalg.norm(x@x.T-y@y.T)
  assert np.isclose(diff,np.sqrt(2)*np.linalg.norm(y-x@(x.T@y)),rtol=1.e-7,atol=1.e-10)
  data['angle'+str(k)]=np.rad2deg(theta)
  data['delta'+str(k)]=diff
  data['axis'+str(k)]=abs(x[:,-1]@y[:,-1])
  data['gap'+str(k)]=w[k]-w[k-1]
 P,Q=[orient(x[:,:3])[0] for x in (U,V)]
 for k,c in enumerate(abs(np.diag(P.T@Q))):data['oriented'+str(k+1)]=c
 for m,X,Y in [('old',U[:,:3],V[:,:3]),('moment3',P,Q)]:
  F,G=[relative_features(x).astype('d') for x in (X,Y)]
  data[m+'_rms']=np.sqrt(((F-G)**2).mean())
 return data
def write(name,items):
 with Path('results/channel_angles_'+name+'.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
def main():
 P=Path('results/channel_packets')
 rows=[compare(P/'en_train.npz')]+[compare(f) for f in sorted(P.glob('*_main.npz'))]
 assert len(rows)==21
 good=[r for r in rows[1:] if r['n']>=400]
 assert len(good)==19
 write('rows',rows)
 summary=[]
 for k in list(rows[0])[2:]:
  v=[r[k] for r in good]
  stat=dict(metric=k,count=len(v),minimum=min(v),median=np.median(v),maximum=max(v),source=rows[0][k])
  summary.append(stat)
  print(k,stat['minimum'],stat['median'],stat['maximum'],stat['source'])
 write('summary',summary)
if __name__=='__main__':main()
