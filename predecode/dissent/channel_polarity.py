"""New signed controls on the individual F16 tables. No data are used for tuning."""
from pathlib import Path
import numpy as np
from polar_order import relative_polarity,canonical,signs
import sys,time,hashlib
ROOT=Path('results')
OUT=ROOT/'channel_polarity';OUT.mkdir(exist_ok=True,parents=True)
MAIN=sorted(s.stem.removesuffix('_main') for s in (ROOT/'channel_packets').glob('*_main.npz'))
D=384
assert len(MAIN)==20
def load(path):
 with np.load(path) as a:return dict(a)
def decode(buf):
 i,j=np.tril_indices(D)
 raw=np.frombuffer(buf,dtype='<f2' if len(buf)==147840 else '<f4').astype('f')
 assert len(raw)==D*(D+1)//2
 K=np.empty((D,D),'f')
 K[i,j]=K[j,i]=raw
 return K
def signed(K,s):return K*s[:,None]*s[None,:]
def match(K,H,diagnostic):
 from moment_order import align
 # Load the controls without writing bytecode outside the working subdirectory.
 sys.dont_write_bytecode=True
 sys.path.insert(0,str(Path('../geometry').resolve()))
 from coupled import iteration,mapping
 sys.path.pop(0)
 data={}
 for name,s in [('clean',np.ones(D,dtype='int8')),('first',diagnostic['first']),('l1',diagnostic['l1'])]:
  h=H if name=='clean' else signed(diagnostic['signed'],s)
  result=align(K,h)
  data['order_'+name]=result['order'].astype('int16')
  data['accepted_'+name]=int(result['passes_assignment'])
 for start in ('random','eig'):
  for step,P,X in iteration(K,diagnostic['signed'],initial=start,steps=24):
   pass
  assert step==24
  q=mapping(P)
  z=np.empty(D,'int8');z[q]=signs(X[np.arange(D),q])
  data['order_'+start]=q.astype('int16')
  data[start]=canonical(z)
 return data
def solve(path,buf,pos,n,seed,tag,kind,extra=None,K=None):
 if path.exists():return
 start=time.process_time()
 H=decode(buf)
 s=np.random.default_rng(seed).choice([-1,1],size=D).astype('int8')
 target=signed(H,s)
 info=relative_polarity(target)
 if K is not None:
  info.update(match(K,H,dict(info,signed=target)))
 hits=[]
 for name in ['first','local','l1']:
  v=int((info[name]==s).sum());hits.append(max(v,D-v))
 assert np.array_equal(np.sort(pos),np.arange(D))
 report=dict(seed=seed,n=n,source=tag,kind=kind,permutation=pos,sha=hashlib.sha256(buf).hexdigest())
 if extra:report.update(extra)
 np.savez_compressed(path,**report,**info)
 print(path.stem,hits,round(info['gap'],4),round(time.process_time()-start,1),flush=True)
def main():
 K=decode(load(ROOT/'channel_synthetic/uniform12.npz')['f16'])
 for j,l in enumerate(MAIN):
  a=load(ROOT/f'channel_packets/{l}_main.npz')
  solve(OUT/f'main_{l}.npz',a['f16'],a['permutation'],len(a['rows']),734635+79*j,l,'main',K=K)
  solve(OUT/f'float_{l}.npz',a['f32'],a['permutation'],len(a['rows']),734635+79*j,l,'float')
def density():
 for j,l in enumerate(MAIN):
  for src in sorted((ROOT/'channel_density').glob(l+'_*.npz')):
   a=load(src)
   solve(OUT/('density_'+src.name),a['f16'],a['permutation'],len(a['rows']),734635+79*j,l,'density')
def models():
 from channel_lineage import SOURCE,pack,branch,read
 from covariance import corr
 pos=np.random.default_rng(751143).permutation(D)
 for tag in SOURCE:
  if all((OUT/f'encoder_{tag}_{view}.npz').exists() for view in ('mean','CLS')):continue
  a=pack(tag,True)
  R=a.pop('residual').astype('d')
  states=read(R+branch(R,a,a),a['length'],a)
  for view,X in states.items():
   H0=corr(X[:,pos].copy())
   h0=H0[np.tril_indices(D)].astype('<f2')
   old=Path('archive/polarity_clipped')/f'encoder_{tag}_{view}.npz'
   if old.exists():assert np.array_equal(load(old)['f16'],h0.view('u1'))
   Z=X[:,pos].astype('d')
   Z-=Z.mean(0)
   lengths=np.linalg.norm(Z,axis=0)
   assert np.all(lengths>0)
   Z/=lengths
   H=Z.T@Z
   h=H[np.tril_indices(D)].astype('<f2')
   buf=h.view('u1')
   assert np.all(np.diag(H).astype('<f2')==1)
   extra=dict(f16=buf,readout=view,gamma_sign=signs(a['gamma']).astype('int8'),
              min_length=lengths.min(),clipped=int((np.diag(H0).astype('<f2')!=1).sum()),
              changed=int((h0!=h).sum()))
   print(tag,view,'norm',extra['min_length'],'diagonals',extra['clipped'],'changed',extra['changed'])
   solve(OUT/f'encoder_{tag}_{view}.npz',buf,pos,len(X),751144,tag,'encoder',extra=extra)
def flores():
 files=sorted((ROOT/'channel_flores_packets').glob('*.npz'))
 if len(files)!=12:
  print('FLORES check deferred',len(files),'of 12 inputs');return
 for j,src in enumerate(files):
  a=load(src)
  for i,key in enumerate(('dev','devtest','both')):
   solve(OUT/f'flores_{src.stem}_{key}.npz',a['f16_'+key],a['permutation_'+key],1024 if i==2 else 512,784221+41*j+i,src.stem,'flores')
if __name__=='__main__':
 flags=sys.argv[1:] or ['main','density','models','flores']
 for k in flags:
  {'main':main,'models':models,'density':density,'flores':flores}[k]()
