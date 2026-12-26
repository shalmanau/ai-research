"""One-file CPU reference. Pinned public data and weights, no login or external writes."""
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
DATA='datasets/mteb/amazon_massive_scenario/resolve/58871793b91addb7c5f7afff26ccf08737fb6697/'
HASH={'config.json':'69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959','tokenizer.json':'0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39','model.safetensors':'1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'}
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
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
def requests_list(root):
 for p,h in HASH.items():yield MODEL+p,root/p,h
 for l in ['en']+LANGS:
  for sp in (('train','validation') if l=='en' else ('train','test')):
   yield DATA+sp+'/'+l+'.json.gz',root/f'massive-{l}-{sp}.json.gz',None
def examples(l,sp,root):
 path=root/f'massive-{l}-{sp}.json.gz'
 rows=[json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
 ids=np.array([int(z['id']) for z in rows])
 assert len(set(ids))==len(ids)
 if sp=='train':
  assert len(ids)==11514
  base=np.random.default_rng(36571).permutation(len(ids))
  pos=lambda j:base[j*512:(j+1)*512]
  seed=5996 if l=='en' else 1712
  ix=np.concatenate([np.random.default_rng(seed+i).permutation(pos(i)) for i in range(3)])
  yield l+'_train',ids[ix],[rows[k]['text'] for k in ix],digest(path)
  if l=='en':
   extra=np.concatenate([base[1536+i*103:1536+i*103+102] for i in range(3)])
   yield 'en_extra',ids[extra],[rows[k]['text'] for k in extra],digest(path)
   use=np.random.default_rng(72711).permutation(np.setdiff1d(np.arange(len(ids)),base[:1845]))
   extra=np.concatenate([np.random.default_rng(65462+59*i).permutation(use[i*3000:i*3000+512]) for i in range(3)])
   yield 'en_dose',ids[extra],[rows[k]['text'] for k in extra],digest(path)
 else:
  assert len(ids)==(2033 if sp=='validation' else 2974)
  yield l+'_'+sp,ids,[a['text'] for a in rows],digest(path)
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
def run():
 t.set_num_threads(min(4,max(1,os.cpu_count() or 1)));t.set_num_interop_threads(1)
 root=Path(tempfile.mkdtemp())
 print('CPU',t.__version__,t.get_num_threads(),flush=True)
 with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(download,requests_list(root)))
 model=E5(root);store={};meta=dict(model=MODEL,dataset=DATA,weights=HASH,torch=t.__version__,info={})
 for l in ['en']+LANGS:
  for sp in (('train','validation') if l=='en' else ('train','test')):
   for key,ids,texts,sha in examples(l,sp,root):
    t0=time.perf_counter();z,n=model.encode(texts)
    store[key]=z;store[key+'_ids']=ids
    meta['info'][key]=dict(sha=sha,tokens=n,n=len(ids),seconds=time.perf_counter()-t0)
    print(key,meta['info'][key],flush=True)
 np.savez('massive_e5.npz',**store)
 Path('massive_e5.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':run()
