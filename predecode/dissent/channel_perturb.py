"""Frozen E5 edits, causal measurement of semantics vs unpaired order estimation."""
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from safetensors import safe_open
from channel_lineage import pack,static,branch,read
from channel_branch import branches,load_weights,ROOT,HASH,Tokenizer,digest
from channel_synthetic import OUT as SYN,read_packet
from channel_boundary import Solver,result,frames,graph_accept,encode,decode,save
from channel_edge_dev import Bank
from channels import classify,train_head,canon,label_rows,TASKS,kernel
from channel_audit import raw
import covariance as c
import sys,time,gc
D=384
OUT=Path('results/channel_perturb');OUT.mkdir(exist_ok=True,parents=True)
import channel_compact
BASE=('full','skip','odd0','plane10','plane100','orth0','orth1','orth2','orth3')
EDIT=BASE+channel_compact.EXTRA
METHOD=('moment3','mid','joint')
IDS=np.arange(D)
def setup():
 a=pack('e5m',True)
 with safe_open(str(ROOT/'model.safetensors'),framework='numpy') as f:
  a['center']=f.get_tensor('encoder.layer.11.attention.output.LayerNorm.bias').astype('d')
 assert digest(ROOT/'model.safetensors')==HASH['model.safetensors']
 a['directions']=static(a)['odd'][0]
 v=a['directions']
 v*=np.sign(v[abs(v).argmax(0),np.arange(2)])
 assert np.allclose(v.sum(0),0.) and np.allclose(v.T@v,np.eye(2))
 return a
def outputs(a,R,F,length,inverse):
 V=a['directions']
 b=a['center']
 u=a['W']@b+a['b']
 f0=a['V']@(u*ndtr(u))+a['c']
 T=F@V-f0@V
 M=.5*a['V'].astype('d')@a['W'].astype('d')
 T_norm=(T*T).sum(1)
 for e in BASE:
  if e=='full':S=R+F
  elif e=='skip':S=R
  elif e=='odd0':S=R+F-(R-b)@M.T
  else:
   if e.startswith('orth'):
    q=np.random.default_rng(633305+int(e[-1])).standard_normal((D,2))
    q-=q.mean(0);q-=V@(V.T@q)
    U=np.linalg.qr(q)[0]
    assert np.allclose(U.sum(0),0.) and np.allclose(V.T@U,0.) and np.allclose(U.T@U,np.eye(2))
    factor=1.
   else:
    U=V
    factor=.1 if e=='plane10' else 1.
   shift=(factor*T)@U.T
   assert np.allclose(np.einsum('ij,ij->i',shift,shift),factor*factor*T_norm,rtol=1.e-9,atol=1.e-12)
   S=R+F-shift
   del shift
  x=read(S,length,a)['mean'][inverse].astype('f')
  assert np.allclose((x*x).sum(1),1.,atol=2.e-6)
  del S
  yield e,x
 yield from channel_compact.outputs(a,R,length,inverse)
def calibrate(a):
 channel_compact.prepare(a)
 if all((OUT/f'cal_{e}.npz').exists() for e in EDIT):return
 R=a['residual'].astype('d');F=branch(R,a,a)
 with np.load('../data/e5/massive_e5.npz') as raw:
  ids=raw['en_dose_ids'];ref=raw['en_dose']
 pos={k:i for i,k in enumerate(a['idx'])};inv=[pos[k] for k in ids]
 assert np.array_equal(a['idx'][inv],ids)
 for e,x in outputs(a,R,F,a['length'],inv):
  if e=='full':
   X=x
   err=float(abs(X-ref).max())
   assert err<5.e-5
  rec=dict(ids=ids,cos=(X*x).sum(1),native_error=err)
  for i in range(4):
   p=np.random.default_rng(659287+47*i).permutation(D)
   sel=slice(None) if i==3 else slice(512*i,512*(i+1))
   buf=encode(c.corr(x[sel][:,p].copy()),'f16')
   rec['f16_'+str(i)]=np.frombuffer(buf,dtype='u1')
   rec['p_'+str(i)]=p.astype('int16')
  save(OUT/f'cal_{e}.npz',**rec)
  print(e,'calibration cosine',float(rec['cos'].mean()),flush=True)
def estimates(K,H):
 s=Solver(K,H)
 x=frames(K,False)[0]['moment3'];y=frames(H,False)[0]['moment3']
 pred=dict(moment3=result(s,x,y),mid=s.prior(0.),joint=Bank(K,H).final('joint'))
 return [(m,z,graph_accept(s.A,s.B,z)[0]) for m,z in pred.items()]
def match():
 K=read_packet(SYN/'uniform12.npz')
 for e in EDIT:
  for i in range(4):
   out=OUT/f'map_{e}_{i}.npz'
   if out.exists():continue
   start=time.process_time()
   with np.load(OUT/f'cal_{e}.npz') as raw:H=decode(raw['f16_'+str(i)].tobytes(),'f16')
   pred=estimates(K,H)
   with np.load(OUT/f'cal_{e}.npz') as raw:p=raw['p_'+str(i)]
   rec=dict(permutation=p)
   hits=[]
   for m,q,ok in pred:
    rec['map_'+m]=q.astype('int16');rec['accepted_'+m]=int(ok)
    assert np.array_equal(np.sort(q),IDS)
    hits.append(int((p[q]==IDS).sum()))
   save(out,**rec)
   print(e,i,round(time.process_time()-start,1),hits,flush=True)
def test(model,tok,a,l):
 path=OUT/f'queries_{l}.npz'
 if path.exists():return
 start=time.process_time()
 samples=raw('massive',l,'test');english=raw('massive','en','test')
 ids=np.array(list(samples))
 terms=[samples[k]['text'] for k in ids]
 assert len(ids)==len(set(ids))==2974
 order,length,R,F=branches(model,tok,terms)
 print(l,'forward',int(length.sum()),round(time.process_time()-start,1),flush=True)
 with np.load('../data/e5/massive_e5.npz') as data:
  src=data['en_dose_ids'];X=data['en_dose']
  if l=='ko':
   assert np.array_equal(ids,data['ko_test_ids'])
   ref=data['ko_test']
 assert not set(src)&set(ids)
 tr=raw('massive','en','train')
 seen={canon(tr[k]['text']) for k in src}
 fresh=np.array([canon(samples[k]['text']) not in seen and canon(english[k]['text']) not in seen for k in ids])
 W,cls=train_head()
 labels=[]
 for names,task in zip(cls,TASKS):
  truth=label_rows(l,task,'test')
  labels.append([names.index(truth[k]) for k in ids])
 rec=dict(ids=ids,train=src,fresh=fresh,gold=np.array(labels,dtype='int16'))
 for e,x in outputs(a,R,F,length,np.argsort(order)):
  if e=='full':
   original=x
   if l=='ko':
    rec['native_error']=float(abs(ref-x).max())
    assert rec['native_error']<5.e-5,rec['native_error']
   else:rec['native_error']=-1.
   base=x@x.T;gram=kernel(base)
  rec['cos_'+e]=(x*original).sum(1)
  g=x@x.T
  rec['dist_'+e]=np.array([np.linalg.norm(g-base)/np.linalg.norm(base),np.linalg.norm(kernel(g)-gram)/np.linalg.norm(gram),np.abs(g-base).max()])
  answers=classify(x,X,W)
  rec['direct_'+e]=answers
  cache={tuple(IDS):answers}
  for i in range(4):
   with np.load(OUT/f'map_{e}_{i}.npz') as z:
    p=z['permutation']
    for m in ['moment3','joint']:
     key=tuple(p[z['map_'+m]])
     if key not in cache:cache[key]=classify(x[:,list(key)].copy(),X,W)
     rec[f'{e}_{i}_{m}']=cache[key]
  print(l,e,'cos',round(float(rec['cos_'+e].mean()),9),'accuracy',np.round((answers==rec['gold']).mean(1),5),'agreement',np.round((answers==rec['direct_full']).mean(1),5),flush=True)
 save(path,**rec)
 print(l,'tested CPU',round(time.process_time()-start,1),flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['cal','match','test']
 if 'cal' in flags:
  a=setup();calibrate(a);del a;gc.collect()
 if 'match' in flags:match()
 if 'test' in flags:
  model=load_weights();assert HASH['tokenizer.json']==digest(ROOT/'tokenizer.json')
  tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_padding();tok.no_truncation()
  a=setup();del a['residual']
  for l in ['en','ko']:
   test(model,tok,a,l);gc.collect()
