"""Generate anonymous E5 reference tables using only the checkpoint and a random seed."""
from pathlib import Path
import numpy as np
import sys,time,json
import covariance as c
from channel_wire import encode,decode
from moment_order import orient,relative_features
from channel_anchor import Solver
from channel_boundary import result,save
from summarize import dump

OUT=Path('results/channel_synthetic');OUT.mkdir(exist_ok=True,parents=True)
PACKETS=Path('results/channel_packets')
ROOT=Path('../cache/multilingual-e5-small')
SEED=122317
MODES=['uniform12','normal12']+['suffix'+str(k) for k in (0,1,2,4,8,12)]
D=384

def load_weights():
 from kaggle_e5 import t,E5,digest,HASH,load_file
 t.set_num_threads(1);t.set_num_interop_threads(1)
 for key in ('model.safetensors','config.json'):assert digest(ROOT/key)==HASH[key]
 model=object.__new__(E5)
 model.c=json.loads((ROOT/'config.json').read_text())
 assert model.c['hidden_size']==D and model.c['layer_norm_eps']==1e-12
 model.w=load_file(str(ROOT/'model.safetensors'))
 return model
def random_inputs(mode,n,seed,vocab):
 rng=np.random.default_rng(seed)
 if mode=='uniform12':return rng.integers(4,vocab,(n,12),dtype='int64')
 return rng.standard_normal((n,12 if mode=='normal12' else 1,D),dtype='float32')

def batch(model,mode,samples,check=False):
 from kaggle_e5 import t,F
 w=model.w;n,h=samples.shape[:2]
 layers=int(mode[6:]) if mode.startswith('suffix') else 12
 def norm(x,k):
  return F.layer_norm(x,(D,),w[k+'.weight'],w[k+'.bias'],model.c['layer_norm_eps'])
 def dense(x,k):
  return F.linear(x,w[k+'.weight'],w[k+'.bias'])
 with t.inference_mode():
  x=t.from_numpy(samples)
  if mode=='uniform12':
   x=w['embeddings.word_embeddings.weight'][x]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:h]
  previous='embeddings.LayerNorm' if layers==12 else 'encoder.layer.'+str(11-layers)+'.output.LayerNorm'
  x=norm(x,previous)
  mask=t.ones((n,h),dtype=t.bool)
  for j in range(12-layers,12):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return dense(x,k+'attention.self.'+part).reshape(n,h,12,32).transpose(1,2)
   out=F.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+dense(out.transpose(1,2).reshape(n,h,D),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+dense(F.gelu(dense(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
  y=F.normalize(x.sum(1)/h,dim=1)
  if check and mode=='uniform12':
   expected=model.forward(t.from_numpy(samples),mask)
   assert t.equal(y,expected)
  return y.numpy()

def generate(model,mode,seed=SEED,n=1536):
 x=random_inputs(mode,n,seed,model.c['vocab_size'])
 y=np.concatenate([batch(model,mode,x[i:i+64],i==0) for i in range(0,n,64)])
 assert y.shape==(n,D) and np.isfinite(y).all() and np.allclose((y*y).sum(1),1.,atol=2.e-6)
 matrix=c.corr(y)
 return dict(n=n,seed=seed,mode=mode,f16=np.frombuffer(encode(matrix,'f16'),dtype='u1'),f32=np.frombuffer(encode(matrix,'f32'),dtype='u1'))
def build():
 model=load_weights()
 for mode in MODES:
  path=OUT/(mode+'.npz')
  if path.exists():continue
  start=time.process_time()
  save(path,**generate(model,mode))
  print(mode,'source generation seconds',round(time.process_time()-start,1),flush=True)

def read_packet(file,precision='f16'):
 with np.load(file) as s:return decode(s[precision].tobytes(),precision)
def representation(K):
 eig,U=np.linalg.eigh(K.astype('d'))
 U=U[:,:3]
 X,g=orient(U)
 return eig,U,relative_features(X)
def solve(K,H):
 s=Solver(K,H)
 x=representation(K)[2];y=representation(H)[2]
 return dict(moment3=result(s,x,y),graph=s.prior(0.))
def diagnostics(K,H):
 a,u,x=representation(K);b,v,y=representation(H)
 cmin=np.linalg.svd(u.T@v,compute_uv=False).min()
 return dict(lambda1=a[0],lambda2=a[1],lambda3=a[2],lambda4=a[3],angle3=np.rad2deg(np.arccos(cmin.clip(0.,1.))),cos1=abs(u[:,0]@v[:,0]),cos2=abs(u[:,1]@v[:,1]),cos3=abs(u[:,2]@v[:,2]),rms=np.sqrt(np.mean((x-y)**2)),graph_cos=np.sum(K*H,dtype='d')/(np.linalg.norm(K)*np.linalg.norm(H)))
def dev():
 rows=[];stats=[]
 for mode in MODES:
  K=read_packet(OUT/(mode+'.npz'))
  for l in ['ru','ko']:
   target=PACKETS/(l+'_main.npz')
   H=read_packet(target)
   maps=solve(K,H)
   with np.load(target) as f:p=f['permutation']
   save(OUT/f'{mode}_{l}.npz',permutation=p,**maps)
   for method,q in maps.items():
    scores=int((p[q]==np.arange(D)).sum())
    rows.append(dict(mode=mode,language=l,method=method,hits=scores,slots=D))
   print(mode,l,[r['hits'] for r in rows[-2:]],flush=True)
 dump('channel_synthetic_dev',rows)
 with np.load('../data/e5/massive_e5.npz') as e:
  reference=c.corr(e['en_dose'])
 for mode in MODES:
  for code in ('f32','f16'):
   V=read_packet(OUT/(mode+'.npz'),code)
   R=decode(encode(reference,code),code)
   diag=diagnostics(V,R)
   stats.append(dict(mode=mode,precision=code,**diag))
   print(mode,code,[(k,round(v,5)) for k,v in diag.items()],flush=True)
 dump('channel_synthetic_diagnostics',stats)
if __name__=='__main__':
 flags=sys.argv[1:] or ['build','dev']
 if 'build' in flags:build()
 if 'dev' in flags:dev()
