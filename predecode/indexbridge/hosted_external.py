"""Independent full SciDocs and BIRCO-DORIS-MAE comparison.
All text and checkpoint inputs are public and pinned by SHA256. No upload or
authorization. Work files are ephemeral. Outputs are metrics, top ten internal
document row numbers and integrity metadata only. Uses four CPU threads.
"""
import os,time,tempfile,sys
CPU_WORKERS=4
os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']=str(CPU_WORKERS)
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
t.set_num_threads(CPU_WORKERS);t.set_num_interop_threads(1)
import torch.nn.functional as TF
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
   return TF.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],self.c['layer_norm_eps'])
  def linear(x,k):return TF.linear(x,w[k+'.weight'],w[k+'.bias'])
  x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
  x=norm(x,'embeddings.LayerNorm')
  for j in range(self.c['num_hidden_layers']):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return linear(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
   out=TF.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+linear(out.transpose(1,2).reshape(B,L,384),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+linear(TF.gelu(linear(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
  m=mask[:,:,None].float()
  return TF.normalize((x*m).sum(1)/m.sum(1),dim=1)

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

F=np.float32
def center(x):
 return x-x.mean(0,keepdims=True)
def rms(x):
 z=center(x)
 scale=np.sqrt(np.mean(np.sum(z*z,axis=1)))
 return z/max(F(scale),F(1.e-7))
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-8)
def Z(x):
 z=x-x.mean(1,keepdims=True)
 return z/np.maximum(np.std(x,axis=1,keepdims=True),1.e-7)

"""Small pinned dependency for an isolated, reproducible lexical baseline."""
from pathlib import Path
import requests,hashlib
name='snowballstemmer-3.0.1-py3-none-any.whl'
digest='6cd7b3897da8d6c9ffb968a6781fa6532dce9c3618a4b127d920dab764a19064'
dest=Path('.deps')/name

"""No encoder inference. Inputs are old document vectors and public text only.

The evaluation driver handles references, labels and training after receiving
one matrix of search scores at a time. This module never receives a model, a
new document vector, a query vector or a relevance label.
"""
from collections import Counter, defaultdict
from functools import lru_cache
import re,sys,time,hashlib
import numpy as np
from scipy.sparse import csr_matrix,issparse
from scipy.special import softmax
K=32; ALPHA=4.;F=np.float32

def timed(stats,name,t0):
 stats[name]=float(round(time.process_time()-t0,6))
 return time.process_time()

def snowball():
 if dest.exists():
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
  sys.path.insert(0,str(dest.absolute()))
 from snowballstemmer.english_stemmer import EnglishStemmer
 obj=EnglishStemmer()
 return lru_cache(maxsize=200000)(obj.stemWord)

def length(x):
 return np.asarray(x.sum(axis=1)).ravel()

def normalize(x):
 norm=np.sqrt(length(x.multiply(x)))
 return x.multiply((1/np.maximum(norm,1.e-8))[:,None]).tocsr()

class Text:
 def __init__(self,docs,queries,stem=False,titles=None):
  vocab={}; transform=snowball() if stem else (lambda token:token)
  def counts(data,fit=False):
   cols=[];starts=[0];values=[]
   for text in data:
    for t,num in Counter(transform(a) for a in re.findall(r'\w+',text.casefold())).items():
     pos=vocab.setdefault(t,len(vocab)) if fit else vocab.get(t)
     if pos is None:continue
     cols.append(pos);values.append(num)
    starts.append(len(cols))
   out=csr_matrix((np.array(values,dtype=F),cols,starts),shape=(len(data),len(vocab)))
   out.sort_indices()
   return out
  self.n=len(docs)
  self.tf=counts(docs,True)
  self.q=counts(queries)
  self.titles=counts(titles) if titles is not None else None
  self.tokens=np.array([len(w) for w in vocab],dtype='i4')
  self.df=np.bincount(self.tf.indices,minlength=len(vocab))
  self.p=(self.df+.5)/(self.n+1)
  self.idf=(-np.log(self.p)).astype(F)
  self.vocab=vocab;self.transform=transform
  self.y=self.bm25(self.tf)
  self.b=(self.q@self.y.T).toarray()
 def bm25(self,x,k1=1.2,b=.75):
  size=length(x)
  adjust=k1*((1-b)+b*size/max(size.mean(),1.))
  y=x.copy()
  y.data=self.idf[y.indices]*(k1+1)*x.data/(x.data+np.repeat(adjust,np.diff(x.indptr)))
  return y
 def title(self):
  return (self.q@self.bm25(self.tf+self.titles).T).toarray()
 def tfidf(self,x):
  y=x.copy()
  y.data=(1+np.log(y.data))*self.idf[y.indices]
  return normalize(y)
 def feedback(self):
  # Fixed RM3-style lexical control on a stemmed corpus.
  h=self.tf.copy()
  mask=(self.df<=.1*self.n)&(self.tokens>=2)
  h.data*=mask[h.indices]
  h.eliminate_zeros()
  h=h.multiply((1/np.maximum(1.,length(h)))[:,None]).tocsr()
  best=np.argsort(-self.b,axis=1,kind='stable')[:,:10]
  vals=np.take_along_axis(self.b,best,axis=1)
  weights=softmax(vals.astype('d'),axis=1)
  w=csr_matrix((weights.ravel(),best.ravel(),np.arange(0,best.size+1,10)),shape=self.b.shape)
  expansion=(w@h).tocsr();expansion.sort_indices()
  for i in range(len(self.b)):
   row=expansion.data[expansion.indptr[i]:expansion.indptr[i+1]]
   if len(row)>10:row[np.argsort(-row,kind='stable')[10:]]=0.
   if len(row):row/=max(row.sum(),1.e-10)
  expansion.eliminate_zeros()
  orig=self.q.multiply((1/np.maximum(1.,length(self.q)))[:,None])
  return (.5*((expansion+orig)@self.y.T)).toarray()

def blocks(docs):
 clusters=defaultdict(list)
 keys=[' '.join(re.findall(r'\w+',d.casefold())) for d in docs]
 for i,key in enumerate(keys):clusters[key].append(i)
 return [clusters[key] for key in keys]

def graph(geometry,excluded,k=K):
 """Exact, stable cosine ranking, excluding identical normalized texts."""
 n=geometry.shape[0]
 assert n>k and max(map(len,excluded))<=n-k
 ids=np.empty((n,k),dtype=np.int32)
 for first in range(0,n,128):
  last=min(n,first+128)
  dot=geometry[first:last]@geometry.T
  if issparse(dot):dot=dot.toarray()
  for i in range(first,last):dot[i-first,excluded[i]]=-np.inf
  ids[first:last]=np.argsort(-dot,axis=1,kind='stable')[:,:k]
 return ids

def adjacency(ids,n):
 k=ids.shape[1]
 a=csr_matrix((np.ones(ids.size,dtype=F),ids.ravel(),np.arange(0,ids.size+1,k)),shape=(n,n))
 assert np.all(np.diff(a.indptr)==k)
 return a


"""Small self-contained factor codes for a retired encoder.

No query vector or relevance judgment enters the fit. Packed payloads use
little-endian FP16 tables. Dimensions and codec are specified by protocol.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
def orient(x):
 # The matrix product is invariant to sign, but the code payload should be stable.
 s=np.sign(x[np.argmax(abs(x),axis=0),np.arange(x.shape[1])])
 return x*np.where(s==0,1.,s)[None,:]
def factors(x):
 x=rms(x.astype('d'))
 n,d=x.shape
 w,v=eigh(x.T@x,driver='evd')
 eig=np.maximum(w[::-1],0.)
 y=x@orient(v[:,::-1])
 y/=np.sqrt(eig+n/d)[None,:]
 assert np.max(abs(y.mean(0)))<1.e-9
 return x,y

def lexical_basis(bm,y):
 # bm is the matrix of corpus-only term payloads, with documents as rows.
 n,d=y.shape
 a=bm.astype('d')
 total=np.asarray(a.sum(0)).ravel()
 var=np.asarray(a.multiply(a).sum(0)).ravel()-total*total/n
 inv=np.divide(1.,np.sqrt(np.maximum(var,0.)),where=var>1.e-14,out=np.zeros_like(var))
 # Center y explicitly so a.T @ centered(y) equals centered(a).T @ y.
 coeff=a.T@(y-y.mean(0))
 coeff*=inv[:,None]
 c=coeff.T@coeff
 vals,w=eigh(c,driver='evd')
 return orient(w[:,::-1]),c

def discarded(w,c,y):
 s=np.eye(len(c))-w@w.T
 discarded=s@c@s
 exact=np.trace((y.T@y)@discarded)
 bound=np.trace(discarded)
 assert -1.e-8<=exact<=bound+1.e-8
 return float(exact),float(bound)

def rotation(d,seed):
 q,r=np.linalg.qr(np.random.default_rng(seed).standard_normal((d,d)))
 return orient(q)

def pack(ids,bits):
 assert bits in (1,2,4,8)
 n,k=ids.shape
 group=8//bits
 assert k%group==0 and ids.min()>=0 and ids.max()<2**bits
 shift=np.arange(group,dtype=np.uint8)*bits
 x=ids.astype('u1').reshape(n,k//group,group)
 return np.bitwise_or.reduce(x<<shift,axis=2).tobytes()

def unpack(payload,n,k,bits):
 group=8//bits
 assert len(payload)==n*k//group
 shift=np.arange(group,dtype=np.uint8)*bits
 raw=np.frombuffer(payload,dtype='u1').reshape(n,k//group,1)
 return ((raw>>shift)&(2**bits-1)).reshape(n,k)

@dataclass(frozen=True)
class Code:
 n:int
 k:int
 bits:int
 mode:str
 payload:bytes
 def read(self):
  if self.mode=='fp32':
   return np.frombuffer(self.payload,dtype='<f4').reshape(self.n,self.k).astype('d')
  size=self.n*self.k*self.bits//8
  idx=unpack(self.payload[:size],self.n,self.k,self.bits)
  table=np.frombuffer(self.payload[size:],dtype='<f2').astype('d')
  if self.mode=='pq':
   assert table.size==self.k*16*3
   return table.reshape(self.k,16,3)[np.arange(self.k)[None,:],idx].reshape(self.n,self.k*3)
  assert self.mode=='scalar' and table.shape==(self.k,)
  if self.bits==1:levels=2.*idx-1.
  elif self.bits==2:levels=np.array([ -1.5104,-.4528,.4528,1.5104 ])[idx]
  else:
   v=2**(self.bits-1)-1
   assert int(idx.max())<=2*v
   levels=idx.astype('d')-v
  return levels*table

def exact(y):
 return Code(len(y),y.shape[1],32,'fp32',y.astype('<f4').tobytes())
def scalar(y,bits):
 n,k=y.shape
 if bits==1:
  scale=np.mean(abs(y),axis=0)
 elif bits==2:
  scale=y.std(0)
 elif bits in (4,8):
  vmax=2**(bits-1)-1
  scale=3*y.std(0)/vmax
 else:raise ValueError(bits)
 fp16=np.maximum(scale,2.**-23).astype('<f2')
 z=y/fp16.astype('d')
 if bits==1:ids=(z>=0).astype('u1')
 elif bits==2:ids=np.searchsorted(np.array([-.9816,0.,.9816]),z).astype('u1')
 else:ids=(np.clip(np.rint(z),-vmax,vmax)+vmax).astype('u1')
 code=Code(n,k,bits,'scalar',pack(ids,bits)+fp16.tobytes())
 assert np.array_equal(unpack(code.payload[:n*k*bits//8],n,k,bits),ids)
 return code

def product(y,seed=672023):
 rng=np.random.default_rng(seed)
 n,d=y.shape
 assert d==384
 books=np.empty((128,16,3),dtype='<f2')
 ids=np.empty((n,128),dtype='u1')
 def nearest(rows,centers):
  return np.argmin((centers*centers).sum(1)[None,:]-2*rows@centers.T,axis=1)
 for j in range(128):
  vals=np.ascontiguousarray(y[:,3*j:3*j+3])
  centroids=vals[rng.choice(n,16,replace=False)].copy()
  for _ in range(12):
   ix=nearest(vals,centroids)
   hist=np.bincount(ix,minlength=16)
   for k in range(3):
    np.divide(np.bincount(ix,weights=vals[:,k],minlength=16),hist,
              out=centroids[:,k],where=hist>0)
  books[j]=centroids
  ids[:,j]=nearest(vals,books[j].astype('d'))
 return Code(n,128,4,'pq',pack(ids,4)+books.tobytes())

def codes(x,y,w):
 # Each yielded state can be decoded without the original axes or vocabulary.
 spec=np.eye(y.shape[1])
 for name,basis in [('principal',spec),('lexical',w)]:
  for k,bits in ((128,4),(64,8),(256,2),(128,32)):
   f=y@basis[:,:k]
   yield name+'_'+str(bits),exact(f) if bits==32 else scalar(f,bits)
 for i,seed in enumerate((672021,672022)):
  f=y@rotation(y.shape[1],seed)
  yield 'random4_'+str(i),scalar(f[:,:128],4)
  yield 'binary_'+str(i),scalar(f,1)
 yield 'pq_factor',product(y)
 yield 'pq_raw',product(x)

def score_code(code,b):
 """For a scalar factor use only decoded rows and the lexical query score."""
 y=code.read()
 return (b@y)@y.T

class Context:
 def __init__(self,t,ids):
  self.a=adjacency(ids,t.n)
  self.k=ids.shape[1];assert self.k==32
  cols=np.unique(t.q.indices)
  self.q=t.q[:,cols].astype('d')
  binary=t.tf[:,cols].copy()
  binary.data[:]=1.
  count=(self.a@binary).tocsr()
  count.data=np.log1p(count.data/(4*t.p[cols][count.indices]))
  self.score=count.T
 def evaluate(self,ix):
  # The omitted constant is independent of the document and cancels in Z.
  return Z((self.q[ix]@self.score).toarray())
 def mean(self,b):
  return Z((self.a@b.T).T/self.k)


"""Only public scholarly retrieval benchmarks. No embeddings or text in the output."""
import io,requests,json,hashlib,time,gc,sys,resource
import numpy as np
from pathlib import Path
from collections import defaultdict
from scipy.sparse import issparse
import pyarrow.parquet as pq

EXTERNAL={
  "scidocs": {
    "corpus": {
      "url": "https://huggingface.co/datasets/BeIR/scidocs/resolve/acebceec772628c6679d76d6cff30ad517d17f4e/corpus/corpus-00000-of-00001.parquet",
      "sha": "e1855cbf47a19e4ff1fc870674c3c441bc5a32a76ecc151851d4452a9aa43a28",
      "name": "corpus-00000-of-00001.parquet"
    },
    "queries": {
      "url": "https://huggingface.co/datasets/BeIR/scidocs/resolve/acebceec772628c6679d76d6cff30ad517d17f4e/queries/queries-00000-of-00001.parquet",
      "sha": "f9ad7adff7d396e652789de371f69b5a3adfa8f39e1f37fff728c231e7db3202",
      "name": "queries-00000-of-00001.parquet"
    },
    "qrels": {
      "url": "https://huggingface.co/datasets/BeIR/scidocs-qrels/resolve/735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc/test.tsv",
      "sha": "dcd3d7f77417294bb6f338537f3c28d8a5ea72b30fe6633f407fa85528767e35",
      "name": "test.tsv"
    }
  },
  "doris": {
    "corpus": {
      "url": "https://huggingface.co/datasets/mteb/BIRCO-DorisMae-Test/resolve/71bd4abb260b3c0e38c51354179e41c16192522a/data/corpus/test-00000.parquet",
      "sha": "d6ac4461a42b43c7237e70caf428af0b874a78c02364db82bd27a970b626c04b",
      "name": "corpus.parquet"
    },
    "qrels": {
      "url": "https://huggingface.co/datasets/mteb/BIRCO-DorisMae-Test/resolve/71bd4abb260b3c0e38c51354179e41c16192522a/data/default/test-00000.parquet",
      "sha": "e3b04f51a097f74d1aa3dffa70eb9643d25a2ee2c104116a44e729efa121ac9e",
      "name": "qrels.parquet"
    },
    "queries": {
      "url": "https://huggingface.co/datasets/mteb/BIRCO-DorisMae-Test/resolve/71bd4abb260b3c0e38c51354179e41c16192522a/data/queries/test-00000.parquet",
      "sha": "aca3680890b1c2ff15db90bc25ba99ceb661086b3a0269421c056c4a723c72e0",
      "name": "queries.parquet"
    }
  }
}
EXSTART=time.monotonic()
def note(*msg):
 print(*msg,'elapsed',round(time.monotonic()-EXSTART,1),'peakRSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def source_bytes(record):
 for trial in range(5):
  try:
   r=requests.get(record['url'],timeout=150)
   r.raise_for_status()
   assert hashlib.sha256(r.content).hexdigest()==record['sha']
   return r.content
  except Exception:
   if trial==4:raise
   time.sleep(2**trial)
def public_data(task):
 files=EXTERNAL[task]
 def text_table(key):
  content=source_bytes(files[key])
  columns=['_id','text']+(['title'] if task=='scidocs' else [])
  data=pq.read_table(io.BytesIO(content),columns=columns,use_threads=False).to_pydict()
  names=list(map(str,data['_id']))
  assert len(names)==len(set(names))
  titles=[(s or '').strip() for s in data.get('title',['']*len(names))]
  texts=[(a+' '+(b or '').strip()).strip() for a,b in zip(titles,data['text'])]
  return names,titles,texts
 ids,titles,docs=text_table('corpus')
 keys,_,queries=text_table('queries')
 obj=source_bytes(files['qrels'])
 if task=='scidocs':
  import csv
  labels=list(csv.DictReader(io.StringIO(obj.decode('utf-8')),delimiter='\t'))
 else:labels=pq.read_table(io.BytesIO(obj),use_threads=False).to_pylist()
 mapped={k:i for i,k in enumerate(ids)}
 pairs=defaultdict(dict)
 unknown=0;repeats=0
 for line in labels:
  q=str(line['query-id']);d=str(line['corpus-id']);score=float(line['score'])
  if d not in mapped:
   unknown+=1
   assert score<=0
   continue
  if q==d and task=='scidocs':
   assert score<=0
   continue
  ix=mapped[d]
  repeats+=int(ix in pairs[q])
  pairs[q][ix]=max(pairs[q].get(ix,0.),score)
 assert set(pairs)==set(keys)
 assert (len(ids),len(keys))==((25657,1000) if task=='scidocs' else (5544,60))
 all_ids=np.arange(len(ids),dtype='i4')
 candidates=[];truth=[]
 for q in keys:
  row=pairs[q]
  if task=='doris':cand=np.array(sorted(row),dtype='i4')
  elif q in mapped:cand=all_ids[all_ids!=mapped[q]]
  else:cand=all_ids
  assert len(cand)>=10 and max(row.values())>0
  candidates.append(cand)
  truth.append({k:v for k,v in row.items() if v>0})
 metrics=dict(dataset=task,queries=len(keys),documents=len(ids),doc_hash=digest_ids(ids),query_hash=digest_ids(keys),
              duplicate_docs=len(ids)-len(set(map(canon,docs))),duplicate_queries=len(keys)-len(set(map(canon,queries))),
              self_ids=len(set(keys)&set(ids)),unknown_zero=unknown,duplicate_pairs=repeats,empty_docs=sum(not s for s in docs),
              min_candidates=min(map(len,candidates)),max_candidates=max(map(len,candidates)),positive=sum(map(len,truth)))
 return dict(ids=ids,keys=keys,titles=titles,docs=docs,queries=queries,candidates=candidates,truth=truth,meta=metrics)

class ExternalRanking:
 def __init__(self,data):
  self.meta=data['meta']
  self.pool=data['candidates'];self.truth=data['truth']
  self.d=1./np.log2(2+np.arange(10))
  self.ideal=np.array([self.d[:len(v)]@sorted(v.values(),reverse=True)[:10] for v in self.truth])
  self.tops={};self.scores={};self.complete={}
 def add(self,key,s,start=0):
  assert np.isfinite(s).all() and s.shape[1]==self.meta['documents']
  if key not in self.tops:
   n=self.meta['queries']
   self.tops[key]=np.empty((n,10),dtype='u2')
   self.scores[key]=np.empty((4,n),dtype='f')
   self.complete[key]=np.zeros(n,dtype='?')
  for j,values in enumerate(s):
   i=start+j
   assert not self.complete[key][i]
   cand=self.pool[i];row=self.truth[i]
   order=cand[np.argsort(-values[cand],kind='stable')[:100]]
   gains=np.array([row.get(int(doc),0.) for doc in order])
   self.tops[key][i]=order[:10]
   self.scores[key][:,i]=((gains[:10]@self.d)/self.ideal[i],np.count_nonzero(gains)/len(row),
                         np.max((gains[:10]>0)/np.arange(1,11)),float(gains[:10].max()==max(row.values())))
   self.complete[key][i]=True
 def write(self,target):
  names=list(self.tops)
  assert all(q.all() for q in self.complete.values())
  m=np.array([self.scores[k] for k in names])
  assert np.isfinite(m).all() and m.min()>=0 and m.max()<=1
  np.savez_compressed(target,names=names,metrics=m,top10=np.array([self.tops[k] for k in names]),meta=json.dumps(self.meta,sort_keys=True))
  note('saved',target,len(names),'methods')

def graph_exact(geometry,excluded):
 n=geometry.shape[0]
 rows=np.empty((n,32),dtype='i4')
 for i in range(0,n,128):
  last=min(n,i+128);col=np.arange(last-i)[:,None]
  scores=geometry[i:last]@geometry.T
  if issparse(scores):scores=scores.toarray()
  for a in range(i,last):scores[a-i,excluded[a]]=-np.inf
  ids=np.argpartition(-scores,32,axis=1)[:,:33]
  values=scores[col,ids]
  order=np.lexsort((ids,-values),axis=1)
  top=ids[col,order]
  tie=scores[col,top[:,31:32]]==scores[col,top[:,32:33]]
  top=top[:,:32]
  if tie.any():top[tie.ravel()]=np.argsort(-scores[tie.ravel()],kind='stable')[:,:32]
  rows[i:last]=top
 return rows
def ex_rows(n):
 for i in range(0,n,64):yield i,slice(i,min(i+64,n))

def fixed_lexical(trial,data,t,excluded):
 raw=Text(data['docs'],data['queries'],False)
 trial.add('raw',raw.b)
 del raw
 trial.add('bm',t.b)
 if trial.meta['dataset']=='scidocs':trial.add('title',t.title())
 trial.add('rm3',t.feedback())
 note('lexical base')
 lex=t.tfidf(t.tf)
 ids=graph_exact(lex,excluded)
 ctx=Context(t,ids)
 for i,ix in ex_rows(len(t.b)):
  trial.add('lex_L',Z(t.b[ix])+ctx.evaluate(ix),i)
 note('lexical context')

def dense_reference(trial,t,key,docs,query):
 for i,ix in ex_rows(len(t.b)):
  s=query[ix]@docs.T
  trial.add(key+'_hybrid',Z(t.b[ix])+Z(s),i)
  trial.add(key+'_dense',s,i)
def retained_index(trial,t,key,docs,excluded):
 n,d=docs.shape
 cols=t.df<=.1*n
 m=np.asarray((t.q[:,cols]>0).sum(axis=1)).ravel()
 ids=graph_exact(unit(center(docs.astype('d'))),excluded)
 ctx=Context(t,ids)
 _,y=factors(docs)
 for i,ix in ex_rows(len(t.b)):
  b=Z(t.b[ix])
  p=Z((Z(t.b[ix].astype('d'))@y)@y.T)
  l=ctx.evaluate(ix)
  v=m[ix,None]/(5.+m[ix,None])
  roc=docs[np.argsort(-t.b[ix],axis=1,kind='stable')[:,:10]].mean(1)-docs.mean(0)
  for name,extra in [('projection',p),('L',l),('F',Z((1.-v)*p+v*l)),('rocchio',Z(roc@docs.T))]:
   trial.add(key+'_'+name,b+extra,i)
 del ctx,ids
 note(key,'no calls')
 w,_=lexical_basis(t.y,y)
 for suffix,code in [('principal',scalar(y[:,:128],4)),('lexical',scalar(y@w[:,:128],4)),('pq',product(y))]:
  z=code.read()
  for i,ix in ex_rows(len(t.b)):
   b=Z(t.b[ix]);s=(Z(t.b[ix].astype('d'))@z)@z.T
   trial.add(key+'_'+suffix,b+Z(s),i)
  trial.meta[key+'_'+suffix+'_bytes']=len(code.payload)
 note(key,'compressed')

def execute_external(task,weights,out,fetch_weights=False):
 data=public_data(task)
 trial=ExternalRanking(data)
 note(task,'source',trial.meta)
 text=Text(data['docs'],data['queries'],True,data['titles'])
 excluded=blocks(data['docs'])
 fixed_lexical(trial,data,text,excluded)
 out.mkdir(parents=True,exist_ok=True)
 target=out/f'{task}_external.npz'
 trial.write(target)
 for key in ('mini','e5'):
  models_or_fail(weights,key,fetch_weights)
  lm=LM(key)
  start_local=time.monotonic()
  bank=encode(lm,data,256)
  elapsed=time.monotonic()-start_local
  del lm
  trial.meta[key]=dict(model=WEIGHTS[key],tokens=int(bank['used'].sum()),seconds=elapsed,
                       truncated=int((bank['lengths']>256).sum()))
  dense_reference(trial,text,key,bank['docs'],bank['queries'])
  retained_index(trial,text,key,bank['docs'],excluded)
  trial.write(target)
  del bank
  gc.collect()

if __name__=='__main__':
 with tempfile.TemporaryDirectory() as work:
  base=Path(work)/'weights'
  dest=Path(work)/name
  fetch('https://files.pythonhosted.org/packages/py3/s/snowballstemmer/'+name,dest,digest)
  for dataset in ('scidocs','doris'):
   execute_external(dataset,base,Path.cwd(),True)
 note('Complete')
