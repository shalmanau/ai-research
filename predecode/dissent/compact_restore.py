"""Constrained final FFN replacements. All trained coefficients use en_dose only."""
from pathlib import Path
import numpy as np
from channel_perturb import setup,branch,read,branches,load_weights,HASH,Tokenizer,digest,ROOT,raw,canon,train_head,classify
from channel_perturb import OUT as PREVIOUS
from channel_compact import STORE
from channel_boundary import decode,encode
from moment_order import align
from covariance import corr
import sys,time,gc
DEST=Path('results/compact_restore');DEST.mkdir(parents=True,exist_ok=True)
D=384
SHARED=('full','skip','project','teacher')
EXTRA=('teacher_project','teacher_random','random_skip','optimized','rank3','rank4','full_project','full_random')
ALL=SHARED+EXTRA
CONSTRAINED={'project','teacher_project','full_project','optimized'}
def load(path):
 with np.load(path) as a:return dict(a)
def atomic(path,items):
 temp=path.with_suffix('.partial.npz')
 np.savez_compressed(temp,**items);temp.replace(path)
def prepare(a):
 path=DEST/'operators.npz'
 if path.exists():return load(path)
 V=a['directions'];U=np.random.default_rng(745115).standard_normal((D,2))
 U=np.linalg.qr(U-U.mean(0))[0]
 stored=load(STORE/'project.npz')
 assert np.allclose(load(STORE/'random_bias.npz')['L'],U)
 assert np.allclose(V,stored['L'])
 R=a['residual'].astype('d');Z=branch(R,a,a)
 assert len(R)==len(Z)==20177
 mu=R.mean(0);nu=Z.mean(0)
 R-=mu;Z-=nu
 G=R.T@R;ridge=.0001*np.trace(G)/D;G+=ridge*np.eye(D)
 B=np.linalg.solve(G,R.T@Z);A=B.T@G@B;N=np.eye(D)-V@V.T
 out=dict(V=V,U=U,training=a['idx'],ridge=ridge,kernel=stored['kernel'])
 for name,rank in [('teacher',2),('rank3',3),('rank4',4),('optimized',2)]:
  constrained=name=='optimized'
  C=N@A@N if constrained else A
  H=np.linalg.eigh(C)[1][:,-rank:]
  L=B@H;offset=(N@nu if constrained else nu)-(mu@L)@H.T
  assert np.allclose(H.T@H,np.eye(rank))
  if constrained:
   assert np.allclose(H.T@V,0.,atol=1.e-10) and np.allclose(offset@V,0.,atol=1.e-10)
  if name=='teacher':
   old=load(STORE/'teacher.npz')
   assert np.allclose(L@H.T,old['L']@old['H'].T,atol=1.e-9,rtol=0.)
   assert np.array_equal(old['training'],a['idx']) and np.isclose(ridge,old['ridge'])
   L,H,offset=old['L'],old['H'],old['offset']
  for key,val in zip(('L','H','offset'),(L,H,offset)):out[name+'_'+key]=val
 atomic(path,out)
 return out
def render(R,F,g,e):
 V=g['V'];U=g['U']
 if e=='skip':return R
 if e=='full':return R+F
 if e=='project':return R-(R@V)@V.T
 if e=='random_skip':return R-(R@U)@U.T
 if e.startswith('full_'):Y=R+F
 else:
  label='teacher' if e.startswith('teacher') else e
  Y=R+(R@g[label+'_L'])@g[label+'_H'].T+g[label+'_offset']
  if e=='optimized':return Y-(R@V)@V.T
 if e.endswith('_project'):Y-=(Y@V)@V.T
 if e.endswith('_random'):Y-=(Y@U)@U.T
 return Y
def vectors(a,g,R,F,length,inverse,edits):
 for e in edits:
  y=render(R,F,g,e)
  x=read(y,length,a)['mean'][inverse].astype('f')
  del y
  assert np.allclose((x*x).sum(1),1.,atol=2.e-6)
  if e in CONSTRAINED:assert np.max(abs(x@g['kernel']))<1.e-6
  yield e,x
def save_extra_sts(k,idx,X,added):
 path=DEST/('sts_'+k+'.npz')
 def cosine(A,B):return np.einsum('ij,ij->i',A.astype('d'),B.astype('d'))
 out={}
 for i,e in enumerate(EXTRA):
  a,b=added[idx[0],i],added[idx[1],i]
  out[e+'_direct']=cosine(a,b)
  out[e+'_mixed']=cosine(X[idx[0],0],b)
 if path.exists():
  old=load(path)
  assert all(np.array_equal(v,old[m]) for m,v in out.items())
 else:atomic(path,out)
def calibration(a,g,model,tok):
 path=DEST/'calibration.npz'
 if path.exists():return
 start=time.process_time()
 local=load(Path('results/channel_packets/en_train.npz'))['rows']
 with np.load('../data/e5/massive_e5.npz') as e:
  train=e['en_dose_ids']
  ids=np.r_[e['en_train_ids'],e['en_extra_ids']]
  bank=np.vstack([e['en_train'],e['en_extra']])
 pos={i:j for j,i in enumerate(ids)}
 ref=bank[[pos[i] for i in local]]
 tr=raw('massive','en','train')
 texts=[tr[i]['text'] for i in local]
 assert len(set(local))==len(local)==1536 and not (set(local)&set(train))
 assert len(set(map(canon,texts)))==len(local)
 assert not set(map(canon,texts))&{canon(tr[i]['text']) for i in train}
 assert set(train)==set(g['training'])
 order,length,R,F=branches(model,tok,texts)
 out=dict(training=train,calibration=local)
 for e,x in vectors(a,g,R,F,length,np.argsort(order),ALL):
  if e=='full':
   err=float(np.max(abs(x-ref)))
   assert err<5.e-5
   out['archive_error']=err;A=x
  out[e+'_cos']=(A*x).sum(1)
  for i in range(4):
   p=np.random.default_rng(847103+37*i).permutation(D)
   sel=slice(None) if i==3 else slice(512*i,512*(i+1))
   out[f'p{i}']=p.astype('int16')
   out[f'{e}_f16_{i}']=np.frombuffer(encode(corr(x[sel][:,p].copy()),'f16'),dtype='u1')
  print('cal',e,round(float(out[e+'_cos'].mean()),7),round(time.process_time()-start,1),flush=True)
 atomic(path,out)
def matches():
 K=decode(load(Path('results/channel_synthetic/uniform12.npz'))['f16'].tobytes(),'f16')
 z=load(DEST/'calibration.npz')
 for e in ALL:
  path=DEST/f'map_{e}.npz'
  if path.exists():continue
  out={}
  for i in range(4):
   H=decode(z[f'{e}_f16_{i}'].tobytes(),'f16')
   r=align(K,H);q=r['order']
   out[f'order_{i}']=q.astype('int16');out[f'accepted_{i}']=int(r['passes_assignment'])
   print('order',e,i,int((z['p'+str(i)][q]==np.arange(D)).sum()),flush=True)
  atomic(path,out)
def test(a,g,model,tok,l):
 path=DEST/f'queries_{l}.npz'
 if path.exists():return
 start=time.process_time()
 prior=load(PREVIOUS/f'queries_{l}.npz')
 cal=load(DEST/'calibration.npz')
 samples=raw('massive',l,'test');ids=np.array(list(samples))
 assert np.array_equal(ids,prior['ids']) and not set(ids)&set(cal['calibration'])
 with np.load('../data/e5/massive_e5.npz') as e:
  X=e['en_dose'];assert np.array_equal(cal['training'],e['en_dose_ids'])
 W,_=train_head()
 order,length,R,F=branches(model,tok,[samples[k]['text'] for k in ids])
 print(l,'forward',int(length.sum()),round(time.process_time()-start,1),flush=True)
 out=dict(ids=ids)
 for e,x in vectors(a,g,R,F,length,np.argsort(order),ALL):
  if e=='full':ref=x
  out[e+'_cos']=(x*ref).sum(1)
  if e in CONSTRAINED:out[e+'_kernel']=x@g['kernel']
  direct=classify(x,X,W)
  if e in SHARED:assert np.array_equal(direct,prior['direct_'+e]),(l,e,int((direct!=prior['direct_'+e]).sum()))
  out[e+'_direct']=direct;table=load(DEST/f'map_{e}.npz')
  cache={tuple(np.arange(D)):direct}
  for i in range(4):
   q=cal[f'p{i}'][table[f'order_{i}']];key=tuple(q)
   if key not in cache:cache[key]=classify(x[:,q].copy(),X,W)
   out[e+'_'+str(i)]=cache[key]
  print(l,e,'accuracy',(direct==prior['gold']).mean(1),'agreement',(direct==prior['direct_full']).mean(1),flush=True)
 atomic(path,out)
if __name__=='__main__':
 flags=sys.argv[1:] or ['cal','match','test']
 if 'cal' in flags or 'test' in flags:
  model=load_weights();a=setup();g=prepare(a);del a['residual']
  assert digest(ROOT/'tokenizer.json')==HASH['tokenizer.json']
  tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_padding();tok.no_truncation()
 if 'cal' in flags:calibration(a,g,model,tok);gc.collect()
 if 'match' in flags:matches()
 if 'test' in flags:
  for language in ('en','ko'):test(a,g,model,tok,language);gc.collect()
