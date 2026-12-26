"""Kaggle reference controls. No installation, no account tokens, no remote code."""
from pathlib import Path
import tempfile, hashlib, gzip, time, json, os, sys, concurrent.futures
import numpy as np
import torch as t
import torch.nn.functional as F
import requests
from safetensors.torch import load_file
from tokenizers import Tokenizer
from scipy.optimize import linear_sum_assignment
LANGS='cmn rus jpn deu fra spa ita por tur ara heb hin kor ell vie tha ukr bel pes ind'.split()
REV='4f65d2990c55534b6aa84eeb7da78b1f13c97426'
BASE='datasets/mteb/tatoeba-bitext-mining/resolve/'+REV+'/test/'
MODELS={'labse':'sentence-transformers/LaBSE/resolve/836121a0533e5664b21c7aacc5d22951f2b8b25b/', 'qe':'Qwen/Qwen3-Embedding-0.6B/resolve/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3/'}
ROOT=Path(tempfile.mkdtemp()) if __name__=='__main__' else Path('data')
smoke=os.getenv('SMOKE')
if smoke:LANGS=LANGS[:2]
dev='cuda' if t.cuda.is_available() else 'cpu'
dt=t.float16 if dev=='cuda' else t.float32
def fetch(path,out):
 dest=ROOT/out
 if dest.exists():return dest
 for i in range(5):
  try:
   with requests.get('https://huggingface.co/'+path,stream=True,timeout=140) as r:
    r.raise_for_status()
    part=dest.with_suffix(dest.suffix+'.part')
    with part.open('wb') as f:
     for block in r.iter_content(2**20):f.write(block)
    part.replace(dest)
   return dest
  except Exception as e:
   if i==4:raise
   time.sleep(2**i)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def loadlang(l):
 path=fetch(BASE+l+'-eng.jsonl.gz','tat.'+l+'.gz')
 data=[json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
 if smoke:data=data[:24]
 return ([row['sentence1'].strip() for row in data],[row['sentence2'].strip() for row in data],digest(path))
def loadweights(tag):
 repo=MODELS[tag]
 hashes={}
 def file(path):
  p=fetch(repo+path,tag+'-'+path.replace('/','-'));hashes[path]=digest(p);return p
 tok=Tokenizer.from_file(str(file('tokenizer.json')))
 tok.no_padding();tok.no_truncation()
 cfg=json.loads(file('config.json').read_text())
 W=load_file(str(file('model.safetensors')))
 if tag=='labse': W.update(load_file(str(file('2_Dense/model.safetensors'))))
 w={k.removeprefix('model.'):v.to(device=dev,dtype=t.float32 if ('norm' in k.lower() or 'linear.' in k or tag=='labse') else dt) for k,v in W.items()}
 return tok,cfg,w,hashes
def labse(ids,w,cfg,n):
 def norm(x,k):
  return F.layer_norm(x.float(),(768,),w[k+'.weight'],w[k+'.bias'],cfg['layer_norm_eps'])
 def proj(x,k):
  return F.linear(x,w[k+'.weight'],w[k+'.bias'])
 B,T=ids.shape
 mask=t.arange(T,device=dev)[None,:]<n[:,None]
 x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:T]
 x=norm(x,'embeddings.LayerNorm')
 for j in range(cfg['num_hidden_layers']):
  a='encoder.layer.'+str(j)+'.'
  def qkv(c):
   return proj(x,a+'attention.self.'+c).reshape(B,T,12,64).transpose(1,2)
  u=F.scaled_dot_product_attention(qkv('query'),qkv('key'),qkv('value'),attn_mask=mask[:,None,None,:])
  x=norm(x+proj(u.transpose(1,2).reshape(B,T,768),a+'attention.output.dense'),a+'attention.output.LayerNorm')
  x=norm(x+proj(F.gelu(proj(x,a+'intermediate.dense')),a+'output.dense'),a+'output.LayerNorm')
 return t.tanh(proj(x[:,0],'linear'))
def qe(ids,w,cfg,n):
 H=cfg['num_attention_heads'];K=cfg['num_key_value_heads'];d=cfg['head_dim']
 def norm(x,k):
  z=x.float()
  return z*t.rsqrt(z.square().mean(-1,True)+cfg['rms_norm_eps'])*w[k+'.weight']
 def proj(x,k):
  return F.linear(x.to(dt),w[k+'.weight'])
 B,T=ids.shape
 freq=1./(cfg['rope_theta']**(t.arange(0,d,2,device=dev).float()/d))
 ang=t.outer(t.arange(T,device=dev),freq).repeat(1,2)
 cs,sn=ang.cos().to(dt),ang.sin().to(dt)
 def rope(x):
  l,r=x.chunk(2,-1)
  return x*cs+t.cat([-r,l],-1)*sn
 x=w['embed_tokens.weight'][ids].float()
 for j in range(cfg['num_hidden_layers']):
  a='layers.'+str(j)+'.';b=a+'self_attn.'
  z=norm(x,a+'input_layernorm')
  def qkv(c):
   h=proj(z,b+c+'_proj').view(B,T,-1,d).transpose(1,2)
   return h if c=='v' else rope(norm(h,b+c+'_norm').to(dt))
  u=F.scaled_dot_product_attention(qkv('q'),qkv('k').repeat_interleave(H//K,1),qkv('v').repeat_interleave(H//K,1),is_causal=True)
  x=x+proj(u.transpose(1,2).reshape(B,T,H*d),b+'o_proj').float()
  z=norm(x,a+'post_attention_layernorm')
  x=x+proj(F.silu(proj(z,a+'mlp.gate_proj'))*proj(z,a+'mlp.up_proj'),a+'mlp.down_proj').float()
 return norm(x[t.arange(B,device=dev),n-1],'norm')
def encode(txt,tag,tok,cfg,w):
 data=[z.ids for z in tok.encode_batch(txt)]
 L=np.array(list(map(len,data)))
 assert L.max()<=cfg['max_position_embeddings'] and L.min()>0
 if tag=='labse':assert tok.id_to_token(data[0][0])=='[CLS]' and tok.id_to_token(data[0][-1])=='[SEP]'
 if tag=='qe':assert data[0][-1]==cfg['eos_token_id'],data[0]
 order=np.argsort(L,kind='stable')
 out=[]
 for p in range(0,len(order),128):
  idx=order[p:p+128];N=L[idx].max();buf=np.zeros((len(idx),N),np.int64)
  for j,i in enumerate(idx):buf[j,:L[i]]=data[i]
  hid=globals()[tag](t.tensor(buf,device=dev),w,cfg,t.tensor(L[idx],device=dev))
  assert t.isfinite(hid).all()
  out.append(F.normalize(hid.float()).cpu().numpy())
 return np.concatenate(out)[np.argsort(order)],L
def stats(S):
 r=-np.partition(-S,3,axis=1)[:,:4].mean(1)
 c=-np.partition(-S,3,axis=0)[:4,:].mean(0)
 D=S-.5*(r[:,None]+c[None,:])
 # Bidirectional rank and a stricter one-to-one pairing task. Shuffle before Hungarian to eliminate order effects.
 rng=np.random.default_rng(5159)
 i,j=rng.permutation(len(S)),rng.permutation(len(S)); A=np.empty(len(S),int)
 u,v=linear_sum_assignment(-S[i][:,j]);A[i[u]]=j[v]
 return np.stack([j[S[:,j].argmax(1)],i[S[i].argmax(0)],j[D[:,j].argmax(1)],i[D[i].argmax(0)],A]).astype('int32')
@t.inference_mode()
def measure(tag,data):
 tic=time.perf_counter();tok,cfg,w,h=loadweights(tag)
 print(tag,'ready',h,round(time.perf_counter()-tic,1),flush=True)
 rows={};meta=dict(models=MODELS,tag=tag,dataset=REV,weights=h,torch=t.__version__,hardware=t.cuda.get_device_name(0) if dev=='cuda' else 'cpu',scores=['lr','rl','lr_csls4','rl_csls4','assignment'],langs={})
 for l,(xx,yy,sha) in zip(LANGS,data):
  tic=time.perf_counter();Z,L=encode(xx+yy,tag,tok,cfg,w);sec=time.perf_counter()-tic
  x,y=np.split(Z,2);S=x@y.T
  rows[l]=stats(S)
  rows[l+'_left']=(x@x.T).astype('float16'); rows[l+'_right']=(y@y.T).astype('float16')
  score=(rows[l]==np.arange(len(xx))).mean(1).round(5).tolist()
  meta['langs'][l]=dict(sha=sha,n=len(xx),tok=int(L.sum()),enc=sec,score=score,first=tok.encode(xx[0]).ids)
  print(tag,l,len(xx),round(sec,2),score,flush=True)
 stem='tatoeba_'+tag
 np.savez_compressed(stem+'.npz',**rows)
 Path(stem+'.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':
 t.set_num_threads(2)
 with concurrent.futures.ThreadPoolExecutor(5) as pool:data=list(pool.map(loadlang,LANGS))
 for tag in MODELS:
  measure(tag,data)
  if dev=='cuda':t.cuda.empty_cache()
