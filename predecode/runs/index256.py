"""BEIR document and query controls for an independent 256-token replication.
Internet inputs are eight pinned public BEIR files and two public safetensor checkpoints.
Writes only numeric NPZ and audit metadata to the current working directory.
No outbound data, accounts, credentials or remote code are used.
"""
import os,time,tempfile
os.environ['OMP_NUM_THREADS']='4'
os.environ['MKL_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

"""Public BEIR text benchmarks. Only the title, text, ID and qrel columns are read."""
import requests,hashlib,time,json
from pathlib import Path
DS={
 'scifact':('b3b5335604bf5ee3c4447671af975ea25143d4f5','2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029'),
 'nfcorpus':('b5026a0e96e8a7ac4f95f482a596389289d46269','a451b3b26d3ae1358f259c1a3a4dd61fcea35a65')}
def fetch(src,dest,sha=None):
 dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
 if not dest.exists():
  for i in range(5):
   try:
    with requests.get(src,stream=True,timeout=140) as r:
     r.raise_for_status()
     with dest.with_suffix('.partial').open('wb') as f:
      for chunk in r.iter_content(2**19):f.write(chunk)
    dest.with_suffix('.partial').replace(dest)
    break
   except Exception as e:
    if i==4:raise
    time.sleep(2**i)
 with dest.open('rb') as f:
  h=hashlib.sha256()
  while block:=f.read(2**19):h.update(block)
  actual=h.hexdigest()
 if sha and actual!=sha:raise ValueError('Digest mismatch for '+dest.name)
 return actual
def get_corpus(folder,task,hashes=None):
 out={}
 for part in ('corpus','queries','train','test'):
  rel=part in ('train','test')
  name=part+'.tsv' if rel else part+'/'+part+'-00000-of-00001.parquet'
  repo=task+('-qrels' if rel else '')
  key=task+'_'+part+Path(name).suffix
  out[key]=fetch('https://huggingface.co/datasets/BeIR/'+repo+'/resolve/'+DS[task][int(rel)]+'/'+name,folder/key,(hashes or {}).get(key))
 return out

"""Public-ID split selection and integrity checks for BEIR."""
from pathlib import Path
import numpy as np
from collections import defaultdict
import pyarrow.parquet as pq, csv,hashlib,re,json

def canon(s):
 return ' '.join(re.findall(r'\w+',s.casefold()))
def qrels(p):
 rows=defaultdict(dict)
 with p.open('rt',encoding='utf-8') as f:
  for row in csv.DictReader(f,delimiter='\t'):
   query,doc,score=row['query-id'],row['corpus-id'],int(row['score'])
   if score<=0:continue
   if doc in rows[query]:assert rows[query][doc]==score
   rows[query][doc]=score
 return dict(rows)
def read_text(p):
 x=pq.read_table(p,columns=['_id','title','text'],use_threads=False).to_pydict()
 ids=[str(v) for v in x['_id']]
 assert len(set(ids))==len(ids)
 return {k:((x['title'][i] or '').strip(),(x['text'][i] or '').strip()) for i,k in enumerate(ids)}
def combined(p):
 return ' '.join(p).strip()
def fetch_data(folder,task):
 def path(s):return folder/(task+'_'+s)
 docs=read_text(path('corpus.parquet'));qt=read_text(path('queries.parquet'))
 tr=qrels(path('train.tsv'));te=qrels(path('test.tsv'))
 assert set(tr)|set(te)<=set(qt)
 for x in (tr,te):
  for q,v in x.items():assert set(v)<=set(docs)
 dt=list(docs)
 t=[k for k in qt if k in te]
 tx={canon(combined(qt[k])) for k in t}
 valid=[k for k in qt if k in tr and k not in te and canon(combined(qt[k])) not in tx]
 r=np.random.default_rng(360173)
 choose=[valid[i] for i in r.permutation(len(valid))[:96]]
 qi=choose+t
 assert len(qi)==len(te)+96 and len(set(qi))==len(qi)
 dx=[combined(docs[k]) for k in dt];qx=[combined(qt[k]) for k in qi]
 assert not any(not a for a in dx+qx)
 dn=[canon(a) for a in dx];doccanon=set(dn)
 y=[tr[k] for k in choose]+[te[k] for k in t]
 meta=dict(documents=len(dx),raw_queries=len(qt),train_qrels_queries=len(tr),test_qrels_queries=len(te),
           train_test_common_ids=len(set(tr)&set(te)),dropped_train=len(tr)-len(valid),
           repeated_docs=len(dn)-len(set(dn)),doc_query_intersection=sum(canon(a) in doccanon for a in qx[96:]),
           repeated_test_queries=len(t)-len(tx),self_qrel_count=sum(k in v for k,v in zip(qi,y)))
 return dict(docs=dx,titles=[docs[k][0] for k in dt],queries=qx,query_ids=qi,doc_ids=dt,qrels=y,audit=meta)
def digest_ids(z):
 return hashlib.sha256(json.dumps(z,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

import os,time
start=time.process_time()
import torch as t
t.set_num_threads(4);t.set_num_interop_threads(1)
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from safetensors.torch import load_file
from tokenizers import Tokenizer
import json
base=None
models={'mini':'all-MiniLM-L6-v2','e5':'multilingual-e5-small'}
class LM:
 def __init__(self,key):
  self.key=key
  root=base/models[key];self.tok=Tokenizer.from_file(str(root/'tokenizer.json'))
  self.tok.no_padding();self.tok.no_truncation()
  self.c=json.loads((root/'config.json').read_text())
  self.w=load_file(str(root/'model.safetensors'))
  assert self.c['hidden_size']==384 and self.c['num_attention_heads']==12 and self.c['hidden_act']=='gelu'
 def forward(self,ids,mask):
  w=self.w;B,L=ids.shape
  def norm(x,k):
   return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],self.c['layer_norm_eps'])
  def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
  x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
  x=norm(x,'embeddings.LayerNorm')
  for j in range(self.c['num_hidden_layers']):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return linear(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
   out=F.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+linear(out.transpose(1,2).reshape(B,L,384),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+linear(F.gelu(linear(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
  m=mask[:,:,None].float()
  return F.normalize((x*m).sum(1)/m.sum(1),dim=1)

"""One fixed pooling, prefix and tokenization policy for both local and hosted runs."""
from pathlib import Path
import numpy as np
import time,os,json,hashlib,gc
WEIGHTS={
 'mini':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41',(
  'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
  '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
  '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db')),
 'e5':('intfloat/multilingual-e5-small','614241f622f53c4eeff9890bdc4f31cfecc418b3',(
  '0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39',
  '69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959',
  '1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'))}
def models_or_fail(root,key,allow):
 name,rev,hs=WEIGHTS[key]
 for path,sha in zip(('tokenizer.json','config.json','model.safetensors'),hs):
  p=root/models[key]/path
  if not p.exists() and not allow:raise FileNotFoundError(p)
  fetch('https://huggingface.co/'+name+'/resolve/'+rev+'/'+path,p,sha)
@t.inference_mode()
def encode(lm,d,max_len,budget=None,checkpoint=None):
 first=time.process_time();key=lm.key;n=len(d['docs'])
 seqs=[('passage: ' if key=='e5' else '')+s for s in d['docs']]+[('query: ' if key=='e5' else '')+s for s in d['queries']]
 tokens=[a.ids for a in lm.tok.encode_batch(seqs,add_special_tokens=True)]
 sep=lm.tok.token_to_id('</s>' if key=='e5' else '[SEP]');cls=lm.tok.token_to_id('<s>' if key=='e5' else '[CLS]')
 assert all(a[0]==cls and a[-1]==sep for a in tokens)
 lengths=np.array(list(map(len,tokens)),dtype=np.int32)
 lens=np.minimum(lengths,max_len)
 tokens=[a[:max_len-1]+[sep] if len(a)>max_len else a for a in tokens]
 order=np.argsort(lens,kind='stable')
 print('rows',len(tokens),'sum token counts',int(lens.sum()),'truncated',int(sum(lengths>max_len)),flush=True)
 total=len(tokens)
 if checkpoint and checkpoint.exists():
  with np.load(checkpoint,allow_pickle=False) as cp:
   assert np.array_equal(cp['order'],order)
   assert cp['key']==key and cp['max_len']==max_len
   out=cp['out'];offset=int(cp['offset'])
 else:
  out=np.zeros((total,384),dtype='f');offset=0
 step=32 if max_len<=128 else 16
 for j in range(offset,total,step):
  i=order[j:j+step];m=lens[i].max()
  x=np.full((len(i),m),lm.c['pad_token_id'],dtype='int64')
  for row,k in enumerate(i):x[row,:lens[k]]=tokens[k]
  mask=np.arange(m)[None,:]<lens[i,None]
  out[i]=lm.forward(t.from_numpy(x),t.from_numpy(mask)).numpy()
  complete=j+len(i)
  if j==offset or complete%256==0 or complete==total:
   print('encoded',complete,'/',total,'model CPU',round(time.process_time()-first,2),'cumulative CPU',round(time.process_time()-start,2),flush=True)
  if complete<total and budget and time.process_time()-start>budget:
   np.savez(checkpoint,key=key,order=order,out=out,offset=complete,max_len=max_len)
   raise TimeoutError('CPU budget for the local encoder spent')
 assert np.isfinite(out).all() and np.max(abs(np.linalg.norm(out,axis=1)-1))<2.e-5
 return dict(docs=out[:n],queries=out[n:],lengths=lengths,used=lens)
def encode_suite(source,weights,out,max_len,hashes,allow=False,budget=None):
 out.mkdir(parents=True,exist_ok=True)
 for task in DS:
  checks=get_corpus(source,task,hashes)
  d=fetch_data(source,task)
  print(task,d['audit'],flush=True)
  for key in ('mini','e5'):
   p=out/f'{task}_{key}_{max_len}.npz'
   if p.exists():continue
   models_or_fail(weights,key,allow)
   first=time.process_time()
   lm=LM(key)
   q=encode(lm,d,max_len,budget,p.with_suffix('.partial.npz'))
   meta=dict(key=key,dataset=task,max_len=max_len,doc_hash=digest_ids(d['doc_ids']),query_hash=digest_ids(d['query_ids']),
             input_sha=checks,model=WEIGHTS[key],torch=str(t.__version__),numpy=str(np.__version__),threads=t.get_num_threads(),
             elapsed=time.process_time()-first,audit=d['audit'])
   tmp=p.with_suffix('.staging.npz')
   np.savez(tmp,**q,meta=json.dumps(meta))
   tmp.replace(p)
   print('done',task,key,'seconds',round(meta['elapsed'],2),'bytes',p.stat().st_size,flush=True)
   del lm,q
   gc.collect()

HASHES={
  "scifact_corpus.parquet": "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
  "scifact_queries.parquet": "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
  "scifact_train.tsv": "a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d",
  "scifact_test.tsv": "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
  "nfcorpus_corpus.parquet": "f2a1c0b570a5efdf23cfa36f5e573d062cc113c6e7251e22c69b323a33ea895e",
  "nfcorpus_queries.parquet": "edd2b878b8130fb3b5e3c4b9428ddc1e67fbd6eedf8ae099fca3b87838ba6b29",
  "nfcorpus_train.tsv": "6336b80f9bffc4f063f3aa450047ad35c0b7c534efe4a6ba35e16dbace047f6a",
  "nfcorpus_test.tsv": "f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a"
}

if __name__=='__main__':
 wall=time.monotonic()
 with tempfile.TemporaryDirectory() as tmp:
  base=Path(tmp)/'weights'
  encode_suite(Path(tmp)/'input',base,Path.cwd(),256,HASHES,True,None)
 print('Completed on',t.get_num_threads(),'CPU threads in',round(time.monotonic()-wall,2),'seconds.',flush=True)
