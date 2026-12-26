"""Alter only lexical/position/type components of synthetic reference generation."""
from channel_synthetic import OUT as BASE,SEED,D,ROOT,PACKETS,generate,read_packet,random_inputs,batch,diagnostics
from channel_boundary import LANGUAGES,frames,save,Solver,result,graph_accept,decode,encode,digest
from pathlib import Path
from types import SimpleNamespace
import covariance as c
import numpy as np
import sys,time,json
OUT=Path('results/channel_positions');OUT.mkdir(exist_ok=True,parents=True)
PROBES=('normal_pt','normal_p','normal_t','word','repeated_pt','cov_pt')
def load_without_words():
 from kaggle_e5 import t,HASH,digest
 from safetensors import safe_open
 t.set_num_threads(1);t.set_num_interop_threads(1)
 for key in ('model.safetensors','config.json'):assert digest(ROOT/key)==HASH[key]
 config=json.loads((ROOT/'config.json').read_text())
 assert config['initializer_range']==.02
 with safe_open(str(ROOT/'model.safetensors'),framework='pt') as f:
  needed=[k for k in f.keys() if k.startswith('encoder.layer.') or k.startswith('embeddings.LayerNorm.') or k in ('embeddings.position_embeddings.weight','embeddings.token_type_embeddings.weight')]
  w={k:f.get_tensor(k) for k in needed}
 assert not any('word_embeddings' in k for k in w)
 return SimpleNamespace(c=config,w=w)
def statistics(W):
 count=len(W)-4;total=np.zeros(D);mat=np.zeros((D,D))
 for a in range(4,len(W),8192):
  x=W[a:a+8192].astype('d')
  total+=x.sum(0)
  mat+=x.T@x
 mean=total/count
 cov=mat/count-np.outer(mean,mean)+1.e-12*np.eye(D)
 return mean,np.linalg.cholesky(cov)
def inputs(mode,model,seed):
 from safetensors import safe_open
 vocab=model.c['vocab_size']
 if mode.startswith('normal'):
  x=random_inputs('normal12',1536,seed,vocab)*model.c['initializer_range']
 else:
  with safe_open(str(ROOT/'model.safetensors'),framework='numpy') as f:
   word=f.get_tensor('embeddings.word_embeddings.weight')
   if mode in ('word','repeated_pt'):
    selected=random_inputs('uniform12',1536,seed,vocab)
    if mode=='repeated_pt':selected=np.repeat(selected[:,:1],12,axis=1)
    x=word[selected].copy()
   else:
    assert mode=='cov_pt'
    mu,L=statistics(word)
    x=(random_inputs('normal12',1536,seed,vocab)@L.T+mu).astype('f')
 suffix=mode.split('_')[-1] if '_' in mode else ''
 if 't' in suffix:x+=model.w['embeddings.token_type_embeddings.weight'][0].numpy()
 if 'p' in suffix:x+=model.w['embeddings.position_embeddings.weight'][:12].numpy()
 return x
def build():
 model=load_without_words()
 for mode in PROBES:
  p=OUT/(mode+'.npz')
  if p.exists():continue
  start=time.process_time()
  x=inputs(mode,model,SEED)
  assert x.shape==(1536,12,384) and x.dtype==np.float32
  y=np.concatenate([batch(model,'normal12',x[i:i+64]) for i in range(0,len(x),64)])
  assert np.allclose((y*y).sum(1),1.,atol=2.e-6)
  M=c.corr(y)
  save(p,n=len(x),seed=SEED,mode=mode,f16=np.frombuffer(encode(M,'f16'),dtype='u1'),input_sha=digest(x.tobytes()),words=int(not mode.startswith('normal')))
  print(mode,round(time.process_time()-start,1),flush=True)
def infer(K,H):
 x=frames(K,False)[0]['moment3'];y=frames(H,False)[0]['moment3']
 s=Solver(K,H)
 pi=result(s,x,y)
 ok,fit=graph_accept(s.A,s.B,pi)
 return pi,ok,fit
def match():
 for mode in PROBES:
  K=read_packet(OUT/(mode+'.npz'))
  for l in LANGUAGES:
   name=OUT/f'{mode}_{l}.npz'
   if name.exists():continue
   path=PACKETS/(l+'_main.npz')
   H=read_packet(path)
   pi,ok,fit=infer(K,H)
   with np.load(path) as s:p=s['permutation']
   save(name,pi=pi,permutation=p,accepted=ok,fit=fit)
   print(mode,l,int((p[pi]==np.arange(D)).sum()),ok,flush=True)
if __name__=='__main__':
 flags=sys.argv[1:] or ['build','match']
 if 'build' in flags:build()
 if 'match' in flags:match()
