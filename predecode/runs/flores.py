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
from pathlib import PurePosixPath
import numpy as np
import sys,time,json,tarfile,hashlib
URL='https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
SHA='b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
LANGS='afr_Latn amh_Ethi ben_Beng bul_Cyrl ces_Latn fin_Latn kat_Geor khm_Khmr mar_Deva swh_Latn urd_Arab yor_Latn'.split()
SPLITS=('dev','devtest')
MODEL_PATH=Path('../cache/multilingual-e5-small')
ARCHIVE=Path('data/flores200_dataset.tar.gz')
OUT=Path('results/channel_flores_packets')
def rows(file):
 assert digest(file)==SHA
 all_data={}
 with tarfile.open(file,'r|gz') as f:
  for item in f:
   path=PurePosixPath(item.name)
   if not item.isfile() or path.suffix[1:] not in SPLITS or path.stem not in LANGS:continue
   name=path.stem;s=path.suffix[1:]
   assert path.parts==('flores200_dataset',s,name+'.'+s)
   raw=f.extractfile(item).read()
   lines=[v.decode('utf-8').strip() for v in raw.split(b'\n')]
   if not lines[-1]:lines.pop()
   assert (name,s) not in all_data and len(lines)>=512 and all(lines)
   all_data[name,s]=lines
 assert len(all_data)==2*len(LANGS)
 return all_data
def choose(text,j,h):
 key=417591+113*j+1000000*h
 idx=np.random.default_rng(key).permutation(len(text))[:512]
 return idx,[text[i] for i in idx]
@t.inference_mode()
def encode_model(model,text):
 seqs=[a.ids for a in model.tok.encode_batch(['query: '+line for line in text])]
 stop=model.tok.token_to_id('</s>');pad=model.tok.token_to_id('<pad>');unk=model.tok.token_to_id('<unk>')
 assert all(a[-1]==stop and len(a)>1 for a in seqs)
 truncated=sum(len(a)>512 for a in seqs)
 seqs=[a if len(a)<=512 else a[:511]+[a[-1]] for a in seqs]
 lens=np.array([len(a) for a in seqs])
 order=np.argsort(lens,kind='stable')
 values=[]
 for i in range(0,len(order),32):
  idx=order[i:i+32];counts=lens[idx]
  ids=np.full((len(idx),int(max(counts))),pad,dtype='int64')
  for l,k in enumerate(idx):ids[l,:counts[l]]=seqs[k]
  mask=np.arange(ids.shape[1])[None,:]<counts[:,None]
  values.append(model.forward(t.from_numpy(ids),t.from_numpy(mask)).cpu().numpy())
 Y=np.concatenate(values)[np.argsort(order)]
 assert Y.shape==(512,384) and np.isfinite(Y).all() and np.allclose((Y*Y).sum(1),1.,atol=2.e-6)
 info=dict(truncated=int(truncated),tokens=int(lens.sum()),unknown=int(sum(a.count(unk) for a in seqs)),
           max_length=int(lens.max()),duplicates=len(text)-len(set(text)))
 return Y,info
def packet(Y,j,h):
 seed=722017+199*j+h
 p=np.random.default_rng(seed).permutation(384)
 X=Y[:,p].copy().astype('f')
 X-=X.mean(0)
 X/=np.linalg.norm(X,axis=0).clip(min=1e-6)
 K=X.T@X
 b=K[np.tril_indices(384)].astype('<f2').view('u1')
 assert b.size==147840 and np.isfinite(K).all()
 return b,p
def generate(model_path,archive,out,cores=1,names=LANGS):
 t.set_num_threads(cores);t.set_num_interop_threads(1)
 out.mkdir(parents=True,exist_ok=True)
 corpus=rows(archive);model=E5(model_path)
 for j,l in enumerate(LANGS):
  if l not in names:continue
  path=out/(l+'.npz')
  if path.exists():continue
  start=time.process_time()
  metadata=dict(archive=SHA,weights=HASH,language=l,torch=t.__version__,threads=cores)
  record={};vectors=[];spellings=[]
  for h,group in enumerate(SPLITS):
   strings=corpus[l,group];indices,text=choose(strings,j,h)
   y,info=encode_model(model,text);vectors.append(y);spellings.extend(text)
   metadata[group]=dict(pool=len(strings),**info)
   record['rows_'+group]=indices
   print(l,group,info,round(time.process_time()-start,1),flush=True)
  vectors.append(np.concatenate(vectors))
  metadata['duplicates']=len(spellings)-len(set(spellings))
  for h,(group,values) in enumerate(zip(SPLITS+('both',),vectors)):
   stream,p=packet(values,j,h)
   record['f16_'+group]=stream
   record['permutation_'+group]=p.astype('int16')
   record['sha_'+group]=hashlib.sha256(stream.tobytes()).hexdigest()
  np.savez_compressed(path,meta=json.dumps(metadata),**record)
  print('saved',path,round(time.process_time()-start,1),flush=True)

def run_all():
 with tempfile.TemporaryDirectory() as tmp:
  weights=Path(tmp)
  tasks=[(MODEL+k,weights/k,h) for k,h in HASH.items()]
  with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(download,tasks))
  file=weights/'flores200_dataset.tar.gz'
  with requests.get(URL,timeout=180,stream=True) as resp:
   resp.raise_for_status()
   with file.open('wb') as f:
    for block in resp.iter_content(2**20):f.write(block)
  assert digest(file)==SHA
  # The first language is run locally to cross-check the full pipeline.
  generate(weights,file,Path.cwd(),cores=min(4,os.cpu_count() or 1),names=LANGS[1:])
if __name__=='__main__':run_all()
