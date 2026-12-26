"""One-file Tatoeba E5 CPU control. Pinned public data and weights, no login or external writes."""
from pathlib import Path
import tempfile,hashlib,time,os,json,gzip,concurrent.futures
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import requests
import torch as t
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors.torch import load_file
MODEL='intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/'
HASH={'config.json':'69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959','tokenizer.json':'0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39','model.safetensors':'1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'}
from scipy.optimize import linear_sum_assignment
LANGS='cmn rus jpn deu fra spa ita por tur ara heb hin kor ell vie tha ukr bel pes ind'.split()
REV='4f65d2990c55534b6aa84eeb7da78b1f13c97426'
BASE='datasets/mteb/tatoeba-bitext-mining/resolve/'+REV+'/test/'
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def download(item):
 url,dest,sha=item
 for attempt in range(6):
  try:
   with requests.get('https://huggingface.co/'+url,stream=True,timeout=140) as r:
    r.raise_for_status()
    with dest.open('wb') as f:
     for block in r.iter_content(2**20):f.write(block)
   if sha:assert digest(dest)==sha
   return
  except Exception as e:
   if attempt==5:raise
   time.sleep(2**attempt)
class E5:
 def __init__(self,root):
  for p,sha in HASH.items():assert digest(root/p)==sha
  self.tok=Tokenizer.from_file(str(root/'tokenizer.json'))
  self.tok.no_padding();self.tok.no_truncation()
  self.c=json.loads((root/'config.json').read_text())
  self.w=load_file(str(root/'model.safetensors'))
  assert self.c['model_type']=='bert' and self.c['num_attention_heads']==12 and self.c['hidden_size']==384
 def forward(self,ids,mask):
  w=self.w;B,L=ids.shape
  def norm(x,k):
   return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],self.c['layer_norm_eps'])
  def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
  x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
  x=norm(x,'embeddings.LayerNorm')
  for j in range(12):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return linear(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
   out=F.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+linear(out.transpose(1,2).reshape(B,L,384),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+linear(F.gelu(linear(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
  m=mask[:,:,None].float()
  return F.normalize((x*m).sum(1)/m.sum(1),dim=1)
 @t.inference_mode()
 def encode(self,texts):
  seqs=['query: '+s for s in texts]
  ids=[x.ids for x in self.tok.encode_batch(seqs)]
  assert all(q[0]==self.tok.token_to_id('<s>') and q[-1]==self.tok.token_to_id('</s>') for q in ids)
  lens=np.array(list(map(len,ids)))
  assert lens.max()<=512
  order=np.argsort(np.asarray(list(map(len,seqs))),kind='stable')
  z=[]
  for a in range(0,len(order),64):
   i=order[a:a+64]
   x=np.full((len(i),int(lens[i].max())),self.tok.token_to_id('<pad>'),dtype='int64')
   for p,j in enumerate(i):x[p,:lens[j]]=ids[j]
   m=np.arange(x.shape[1])[None,:]<lens[i,None]
   z.append(self.forward(t.from_numpy(x),t.from_numpy(m)).numpy())
  vectors=np.concatenate(z,axis=0)[np.argsort(order)]
  assert np.isfinite(vectors).all()
  return vectors,int(lens.sum())
def stats(S):
 r=-np.partition(-S,3,axis=1)[:,:4].mean(1)
 c=-np.partition(-S,3,axis=0)[:4,:].mean(0)
 D=S-.5*(r[:,None]+c[None,:])
 # Bidirectional rank and a stricter one-to-one pairing task. Shuffle before Hungarian to eliminate order effects.
 rng=np.random.default_rng(5159)
 i,j=rng.permutation(len(S)),rng.permutation(len(S)); A=np.empty(len(S),int)
 u,v=linear_sum_assignment(-S[i][:,j]);A[i[u]]=j[v]
 return np.stack([j[S[:,j].argmax(1)],i[S[i].argmax(0)],j[D[:,j].argmax(1)],i[D[i].argmax(0)],A]).astype('int32')

def run():
 t.set_num_threads(min(4,max(1,os.cpu_count() or 1)));t.set_num_interop_threads(1)
 root=Path(tempfile.mkdtemp())
 req=[(MODEL+k,root/k,h) for k,h in HASH.items()]
 req.extend((BASE+l+'-eng.jsonl.gz',root/f'tat.{l}.gz',None) for l in LANGS)
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(download,req))
 model=E5(root);store={}
 meta=dict(model=MODEL,dataset=REV,weights=HASH,torch=t.__version__,hardware='cpu',scores=['lr','rl','lr_csls4','rl_csls4','assignment'],langs={})
 for l in LANGS:
  path=root/f'tat.{l}.gz'
  data=[json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
  assert 100<=len(data)<=1000
  txt=[r[key].strip() for key in ('sentence1','sentence2') for r in data]
  tic=time.perf_counter();z,n=model.encode(txt);sec=time.perf_counter()-tic
  x,y=np.split(z,2)
  store[l]=stats(x@y.T)
  store[l+'_x']=x;store[l+'_y']=y
  store[l+'_left']=(x@x.T).astype('float16'); store[l+'_right']=(y@y.T).astype('float16')
  score=(store[l]==np.arange(len(data))).mean(1).round(5).tolist()
  meta['langs'][l]=dict(sha=digest(path),n=len(data),tok=n,enc=sec,score=score,first=model.tok.encode('query: '+txt[0]).ids)
  print('e5',l,len(data),round(sec,2),score,flush=True)
 assert sum(v['n'] for v in meta['langs'].values())==19548
 np.savez_compressed('tatoeba_e5.npz',**store)
 Path('tatoeba_e5.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
