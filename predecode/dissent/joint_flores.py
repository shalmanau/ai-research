"""Post-result consistency proof by byte equality, after scoring both studies."""
from pathlib import Path
import numpy as np
import csv,hashlib
ROOT=Path('results')
def load(p):
 with np.load(p) as z:return dict(z)
def signs(buf,v):
 i,j=np.tril_indices(384)
 mask=np.where(v[i]==v[j],0,32768).astype('<u2')
 return (buf.view('<u2')^mask).view('u1')
def run():
 files=sorted((ROOT/'channel_flores_packets').glob('*.npz'));assert len(files)==12
 records=[]
 for j,path in enumerate(files):
  packets=load(path)
  for i,key in enumerate(('dev','devtest','both')):
   n=f'{path.stem}_{key}.npz'
   a=load(ROOT/'channel_polarity'/('flores_'+n))
   b=load(ROOT/'channel_flores'/n)
   assert int(a['seed'])==784221+41*j+i
   s=np.random.default_rng(int(a['seed'])).choice([-1,1],size=384)
   raw=packets['f16_'+key]
   scrambled=signs(raw,s)
   assert np.array_equal(scrambled,signs(raw,-s))
   for estimator in ('local','l1'):
    z=a[estimator]
    fixed=signs(scrambled,z)
    assert np.array_equal(raw,fixed)
    digest=hashlib.sha256(fixed).hexdigest()
    assert digest==str(b['right_sha'])==str(packets['sha_'+key])==str(a['sha'])
    assert np.array_equal(a['permutation'],b['permutation'])
    order=b['map_uniform12'];assert np.array_equal(np.sort(order),np.arange(384))
    position=b['permutation'][order]==np.arange(384)
    joint=position&((s[0]*z)[order]==s[order])
    assert np.all(joint)
    records.append(dict(language=path.stem,split=key,method=estimator,n=int(a['n']),raw_sha=digest,signed_sha=hashlib.sha256(scrambled).hexdigest(),changed_bytes=int((raw!=scrambled).sum()),first=int(s[0]),joint_bits=int(joint.sum())))
 with (ROOT/'channel_flores_joint.csv').open('w') as stream:
  w=csv.DictWriter(stream,fieldnames=records[0]);w.writeheader();w.writerows(records)
 assert len(records)==72
 print('Verified byte identity after sign correction on 36 F16 packets with both estimators.')
if __name__=='__main__':
 if not __debug__:raise SystemExit('Run without -O')
 run()
