import os
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS RAYON_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import math,json,gzip,re,time,collections
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
from fetch import read
paths={'q2':'../cache/Qwen2.5-0.5B-Instruct','sm':'../cache/SmolLM2-360M-Instruct','q3':'../../frontier/cache/Qwen3-Embedding-0.6B','mb':'../../deeper/cache/mbert'}
def norm(x):return x/np.linalg.norm(x,axis=1,keepdims=True).clip(min=1e-8)
def pcos(x):return norm(x-x.mean(0))
def normalize(x):return x/np.mean(x,axis=1,keepdims=True).clip(min=1e-6)
def spnorm(x):
 z=np.asarray(x.multiply(x).sum(axis=1)).ravel()
 return sparse.diags(1/np.sqrt(z.clip(min=1e-8)))@x
class Table:
 def __init__(self,name):
  self.name=name
  path=Path(paths[name]); self.tok=Tokenizer.from_file(str(path/'tokenizer.json'));self.tok.no_padding();self.tok.no_truncation()
  model=path/'model.safetensors'
  with open(model,'rb') as f:
   n=int.from_bytes(f.read(8),'little'); blob=json.loads(f.read(n))
  k=next(k for k in blob if k.endswith(('word_embeddings.weight','embed_tokens.weight')))
  z=blob[k]
  self.data=np.memmap(model,dtype={'BF16':'uint16','F16':'float16','F32':'float32'}[z['dtype']],mode='r',offset=8+n+z['data_offsets'][0],shape=tuple(z['shape']))
 def embs(self,ids):
  u=self.data[ids]
  return (u.astype('uint32')<<16).view('float32') if u.dtype==np.uint16 else u.astype('float32')
 def encode(self,texts,mode):
  if mode=='raw':x=texts
  elif mode=='lower': x=[' '+s.strip().lower() for s in texts]
  elif mode=='plain':x=[' '+re.sub(r'[^\w]+',' ',s.lower()).strip() for s in texts]
  else:raise KeyError(mode)
  return [a.ids for a in self.tok.encode_batch(x,add_special_tokens=False)]
class Side:
 def __init__(self,table,texts,mode):
  toks=table.encode(texts,mode)
  self.ids,ii=np.unique(np.array(sum(toks,[])),return_inverse=True)
  mat=sparse.csr_matrix((np.ones(len(ii),'float32'),ii,np.cumsum([0]+[len(z) for z in toks])),shape=(len(toks),len(self.ids)))
  mat.sum_duplicates();self.T=mat
  self.df=np.diff(mat.tocsc().indptr).astype('float32')
  self.p=self.df/len(texts);self.idf=np.log(1/self.p)
  self.E=table.embs(self.ids)
  self.L=np.array(list(map(len,toks)))
  self.n=len(texts)
  self.tf=spnorm(mat.multiply(self.idf)).tocsr()
  self.c=norm(self.E-self.E.mean(0))
 def center(self,d=0):
  if d==0:return self.c
  return norm(self.E-np.average(self.E,axis=0,weights=self.p**d))
def matgram(A,C,B):
 return (B@(A@C).T).T
def greedy(S):
 return np.stack([S.argmax(1),S.argmax(0)])
def csls(S,k=4):
 r=-np.partition(-S,k-1,axis=1)[:,:k].mean(1)
 c=-np.partition(-S,k-1,axis=0)[:k,:].mean(0)
 return S-.5*(r[:,None]+c[None,:])
def stats(S,iy,exact=False):
 n,m=S.shape
 p=greedy(S)
 out=[(iy[p[0]]==np.arange(n)).mean(), (p[1]==iy).mean()]
 if exact:
  i,j=linear_sum_assignment(-S)
  out.append((iy[j]==i).mean())
 return out
def lexical(A,B):
 # source and target are aligned only by token ID
 u,x,y=np.intersect1d(A.ids,B.ids,return_indices=True)
 def bm25(W,x,R,y):
  K=1.2*(.25+.75*W.L/W.L.mean())
  z=W.T[:,x].tocoo()
  s=z.data/(z.data+K[z.row])*W.idf[x[z.col]]
  return (sparse.csr_matrix((s,(z.row,z.col)),shape=z.shape)@R.T[:,y].T).toarray()
 return bm25(A,x,B,y)+bm25(B,y,A,x).T
def pair(lang='zh-CN',seed=111,n=1000,test=False):
 if test:
  with gzip.open('data/tat.'+lang+'.gz','r') as f:raw=[json.loads(line) for line in f]
  X=[r['sentence1'].strip() for r in raw];Y=[r['sentence2'].strip() for r in raw]
 else:
  X,Y=[[r['text'] for r in read('massive',l,'validation')] for l in [lang,'en']]
  assert len(X)==len(Y) and [r['id'] for r in read('massive',lang,'validation')]==[r['id'] for r in read('massive','en','validation')]
 rng=np.random.default_rng(seed)
 s=rng.choice(len(X),min(n,len(X)),replace=False);iy=rng.permutation(len(s))
 return [X[i] for i in s],[Y[i] for i in s[iy]],iy,s
def score(A,B,full=False,ablate=False):
 X=A.T@A.E;Y=B.T@B.E
 yield 'raw',norm(X)@norm(Y).T
 yield 'center',pcos(X/np.maximum(A.L[:,None],1))@pcos(Y/np.maximum(B.L[:,None],1)).T
 yield 'bm25',lexical(A,B)
 yield 'tfidf',norm(A.tf@A.E)@norm(B.tf@B.E).T
 yield 'tfcenter',pcos(A.tf@A.c)@pcos(B.tf@B.c).T
 for d in [0,.5,1.0]:
  C=A.center(d)@B.center(d).T
  yield 'centerpow'+str(d),matgram(A.tf,C.clip(min=0)**3,B.tf)
  Q=csls(C,10)
  yield 'csls'+str(d),matgram(A.tf,Q.clip(min=0),B.tf)
  if d==0:
   for p in (1,2,4,8): yield 'pow'+str(p),matgram(A.tf,C.clip(min=0)**p,B.tf)
   yield 'cls2',matgram(A.tf,Q.clip(min=0)**2,B.tf)
   yield 'sink',matgram(A.tf,np.exp(C*15),B.tf)
def pilot():
 import sys
 m=Table(sys.argv[1] if len(sys.argv)>1 else 'q2')
 for lang in ('zh-CN','ru','de','ja','es','ar'):
  X,Y,iy,s=pair(lang,n=512)
  for mode in ('raw','plain'):
   A=Side(m,X,mode);B=Side(m,Y,mode)
   print(lang,mode,A.E.shape,B.E.shape,flush=True)
   for method,S in score(A,B):
    print(method,np.round(stats(S,iy,True),3),flush=True)
if __name__=='__main__':pilot()
