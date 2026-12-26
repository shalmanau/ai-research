"""Previously defined channel order, relative sign and gain recovery experiments."""
from pathlib import Path
import numpy as np
from frame_stream import Layer,measure,read,normalize
from channel_audit import raw,canon,replay_head,predict,LANGS,truth
import time,sys,hashlib,json,gzip,functools
ROOT=Path('results/frame_transfer');ROOT.mkdir(exist_ok=True,parents=True)
E5=Path('../data/e5/massive_e5.npz')
ENCODERS={'mini6':'en','rubert':'ru','zhbge':'zh-CN'}
DECODERS={'q05':12,'sm':16}
GROUPS=tuple('e5-'+l for l in LANGS)+tuple(ENCODERS)+tuple(DECODERS)
# k, mode, preconditioning, leaky, downstream precision
ARMS=dict(expand=(2,'expand',False,False,'f4'),reversible=(2,'expand',True,True,'f2'),project=(4,'project',False,False,'f2'),
          plain16=(2,'expand',False,False,'f2'),rotate=(2,'expand',True,False,'f2'),leaky=(2,'expand',False,True,'f2'),
          plain4=(4,'expand',False,False,'f2'),reversible4=(4,'expand',True,True,'f2'),
          project2=(2,'project',False,False,'f2'),project8=(8,'project',False,False,'f2'))
PRIMARY=('expand','reversible','project')
NAMES=('ref','oracle','fixed','unit')
def setup(d,name):
 k,mode,rot,leaky,wire=ARMS[name]
 return Layer(d,k,mode,rot,leaky),wire

def metadata(n,seed):
 rng=np.random.default_rng(seed)
 return rng.permutation(n),rng.choice([-1,1],size=n),np.exp(rng.uniform(-2,2,n))
def digest(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def same(x,y):return np.array([hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest() for z in [x,y]])
def load(p):
 with np.load(p) as z:return dict(z)
def save(p,z):
 tmp=p.with_suffix('.partial.npz')
 np.savez_compressed(tmp,**z);tmp.replace(p)
@functools.lru_cache(maxsize=1)
def english():
 with np.load(E5) as z:
  X=z['en_dose'];ix=z['en_dose_ids']
 names,W=replay_head(ix,X)
 return X,ix,names,W
def head(q):
 X,_,_,W=english()
 return predict(X,W,q.astype('f')).astype('u1')
def members(tag):
 records={}
 if tag.startswith('e5-'):
  l=tag.split('-',1)[1]
  with np.load(E5) as z:
   X,Y=z[l+'_train'],z[l+'_test']
   a,b=z[l+'_train_ids'],z[l+'_test_ids']
  _,training,classes,_=english()
  assert not set(training)&(set(a)|set(b))
  records.update(gold=truth(l,b,classes),head_train=training,exact_old=head(Y))
  seen=[]
  for lang in ('en',l):
   tr=raw('massive',lang,'train',lang+'_train' if lang!='en' else 'en_dose')
   te=raw('massive',lang,'test',lang+'_test' if lang!='en' else None)
   used={canon(tr[k]['text']) for k in set(training)|set(a)}
   seen.append([canon(te[k]['text']) in used for k in b])
  records['fresh']=~np.asarray(seen).any(0)
 elif tag in ENCODERS:
  l=ENCODERS[tag];keys=[];v=[]
  for split in ['test','validation']:
   path=Path(f'../cache/embed_{l}_{l}_massive_{split}.npz')
   z=load(path)
   keys.extend(z['ids'].astype('int64'));v.append(z['vec'][:,1])
   records[split+'_file_sha']=digest(path)
  assert len(keys)==2048
  allv=np.vstack(v);X,Y=allv[:1024],allv[1024:]
  a,b=np.split(np.array(keys),2)
 else:
  arrays=[]
  for corpus,count in [('wiki',24),('sber',12)]:
   path=Path('../cache/cortex')/f'{tag}-{corpus}-{DECODERS[tag]}-0.npy'
   z=np.load(path)
   records[corpus+'_file_sha']=digest(path);records[corpus+'_shape']=z.shape
   assert z.shape[:2]==(48,128)
   arrays.append(z[:count,4:].reshape(count*124,-1))
  X,Y=arrays;a=np.arange(len(X));b=np.arange(len(Y))+len(X)
 assert X.ndim==Y.ndim==2 and len(set(a))==len(a)==len(X) and len(set(b))==len(b)==len(Y) and not set(a)&set(b)
 assert X.shape[1]==Y.shape[1] and np.isfinite(X).all() and np.isfinite(Y).all()
 records.update(calibration=a,queries=b,x_sha=same(X,Y),dimension=X.shape[1],tag=tag)
 X,Y=normalize(X.astype('d')),normalize(Y.astype('d'))
 def hashes(z):return [hashlib.sha256(row.tobytes()).digest() for row in z]
 hx=set(hashes(X));hy=hashes(Y);gallery=set(hy[:256])
 records['cal_duplicates']=len(X)-len(hx);records['test_duplicates']=len(Y)-len(set(hy))
 records['overlap']=np.array([q in hx for q in hy]);records['bank_overlap']=np.array([q in gallery for q in hy[256:]])
 return X,Y,records
def predict_task(tag,q,reference):
 if tag.startswith('e5-'):return head(q)
 return (q[256:]@reference[:256].T).argmax(1).astype('i2')
def one(tag,X,Y,arm,trial):
 d=X.shape[1];spec,precision=setup(d,arm)
 seed=361817+149*GROUPS.index(tag)+18031*trial
 p,s,g=metadata(spec.output_size,seed);inv=np.argsort(p)
 U,forward,inverse=spec.operators()
 def ports(z):
  a=(z.astype('f')[:,p]*(g*s)).astype(precision)
  assert np.max(abs(a))<64000
  return a
 transmitted=forward(X);rx=ports(transmitted)
 v=np.max(abs(transmitted@U))
 assert v<1.e-10
 payload,values=measure(rx,spec.extra)
 failure=''
 try:result=read(spec,payload)
 except ValueError as e:
  if str(e)!='zero or nearly zero row':raise
  failure=str(e)
  result=None
 y0=forward(Y);obs=ports(y0)
 exact=inverse(y0)
 if spec.mode=='expand':assert np.max(abs(Y-exact))<1.e-10
 raw=normalize(y0)
 m=min(len(raw),256)
 sim=raw[:m]@raw[m:].T-Y[:m]@Y[m:].T
 record=dict(seed=seed,n=spec.output_size,k=spec.extra,trial=trial,wire=precision,name=arm,source=tag,
             packet=np.frombuffer(payload,dtype='u1'),eigen=values,null=v,abs_dot_max=abs(sim).max(),abs_dot_mean=abs(sim).mean(),
             first_sign=int(s[0]),accepted=int(result is not None and result.discrepancy<1.e-6),failure=failure)
 values=[('ref',exact),('oracle',inverse(obs[:,inv]*(s[inv]/g[inv])))]
 if result is not None:
  record.update(order=result.order.astype('i2'),sign=result.sign.astype('i1'),gain=result.relative_gain,initial=result.initial.astype('i2'),
                cost=result.discrepancy)
  values.extend([('fixed',inverse(result.restore(obs,int(s[0])))),('unit',inverse(result.restore(obs,int(s[0]),False)))])
 for name,value in values:
  assert value.shape==Y.shape and np.allclose((value*value).sum(1),1.)
  record[name+'_delta']=np.linalg.norm(value-Y,axis=1).astype('f')
  if name=='fixed':record['sensor_delta']=np.linalg.norm(value-exact,axis=1).astype('f')
  record[name+'_pred']=predict_task(tag,value,Y)
 return record
def run():
 started=time.process_time()
 selected=[s for s in sys.argv[1:] if s in GROUPS] or GROUPS
 primary='--primary' in sys.argv
 for tag in selected:
  configs=[(case,trial) for trial in range(1 if primary else 3) for case in (PRIMARY if trial or primary else ARMS)]
  pending=[(arm,trial,ROOT/f'{tag}_{arm}_{trial}.npz') for arm,trial in configs if not (ROOT/f'{tag}_{arm}_{trial}.npz').exists()]
  if not pending:continue
  X,Y,q=members(tag)
  src=ROOT/f'{tag}.npz'
  if src.exists():assert np.array_equal(load(src)['x_sha'],q['x_sha'])
  else:
   q['base_pred']=predict_task(tag,Y,Y)
   save(src,q)
  for arm,trial,path in pending:
   t0=time.process_time();a=one(tag,X,Y,arm,trial)
   save(path,a)
   if 'order' not in a:
    print(tag,arm,trial,'REJECTED',a['failure'],round(time.process_time()-started,1),flush=True)
    continue
   p,sign,g=metadata(int(a['n']),int(a['seed']));order=a['order']
   found=(p[order]==np.arange(len(order)))&(sign[order]==a['first_sign']*a['sign'])
   print(tag,arm,trial,int(found.sum()),int(a['n']),np.median(a['fixed_delta']),a['cost'],round(time.process_time()-t0,1),round(time.process_time()-started,1),flush=True)
if __name__=='__main__':run()
