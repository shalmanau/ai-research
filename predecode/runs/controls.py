"""Offline source bundle for public MASSIVE validation and graph-matching controls.
Defaults to four CPU workers, no account login. Download pinned public data only.
Run with "smoke" to test the numerical interface with n=144.
"""
from pathlib import Path
import sys,os,hashlib,tempfile,shutil,json
SOURCES={}
SOURCES['fetch.py']=r'''import os,requests, pathlib,gzip,json,collections
P=pathlib.Path('data');P.mkdir(exist_ok=True)
tasks={'massive':('mteb/amazon_massive_scenario/resolve/58871793b91addb7c5f7afff26ccf08737fb6697/{s}/{l}.json.gz',['zh-CN','en','ja','zh-TW','ru','es','fr','de','ko','ar']),'review':('mteb/amazon_reviews_multi/resolve/c379a6705fec24a2493fa68e011692605f44e119/{l}/{s}.jsonl',['zh','en','ja','de','fr','es'])}
def read(task,lang,split):
 path=P/f'{task}-{lang}-{split}.json.gz'
 if not path.exists():
  r=requests.get('https://huggingface.co/datasets/'+tasks[task][0].format(l=lang,s=split),timeout=45);r.raise_for_status()
  buf=r.content
  if buf[:2]!=b'\x1f\x8b':buf=gzip.compress(buf)
  path.write_bytes(buf)
 return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]
if __name__=='__main__':
 import time
 for s in ['validation','test']:
  for task,(_,langs) in tasks.items():
   for l in langs:
    try:
     rows=read(task,l,s); print(task,l,s,len(rows),rows[0],collections.Counter(a.get('label') for a in rows),flush=True)
    except Exception as e: print(e)
    time.sleep(.25)
'''
SOURCES['retrieve.py']=r'''import os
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
'''
SOURCES['refine.py']=r'''from retrieve import *
def distance(S):
 z=S-S.mean(0)-S.mean(1)[:,None]+S.mean()
 return z/np.std(z).clip(min=1e-8)
def cal(S,kind='rank'):
 if kind=='csls':return csls(S)
 if kind=='rank':return distance(S)
 if kind=='unit':return norm(norm(S).T).T * np.float32(math.sqrt(len(S)))
 if kind=='mad':
  x=S-S.mean(axis=0,keepdims=True)-S.mean(axis=1,keepdims=True)+S.mean()
  return x/np.sqrt((x.std(0)+1e-8)*(x.std(1,keepdims=True)+1e-8))
 return S
def sink(S,inv=1,nit=12):
 M=np.exp(((S-S.max(1,keepdims=True))*inv).clip(-50,0))
 for j in range(nit):
  M/=M.sum(0,keepdims=True);M/=M.sum(1,keepdims=True)
 return M
def graph(A,kind='bow',power=.5,neg=True,clean=True):
 if kind=='bow':
  z=spnorm(A.T.multiply((A.p.clip(min=.001))**(-power)))
  G=(z@z.T).toarray()
 elif kind=='tf':
  z=A.tf;G=(z@z.T).toarray()
 elif kind=='latent':
  z=pcos(A.tf@A.c)
  G=z@z.T
 elif kind=='mixed':
  G=graph(A,'bow',power,False,False)+graph(A,'latent',power,False,False)*.25
 if neg:G-=G.mean(1,keepdims=True)
 if clean:np.fill_diagonal(G,0)
 return norm(G.clip(min=0))
def base(A,B):
 X=A.T@A.E;Y=B.T@B.E
 yield 'raw',norm(X)@norm(Y).T
 yield 'center',pcos(X/np.maximum(A.L[:,None],1).astype('float32'))@pcos(Y/np.maximum(B.L[:,None],1).astype('float32')).T
 yield 'bm',lexical(A,B).astype('float32')
 yield 'tfidf',norm(A.tf@A.E)@norm(B.tf@B.E).T
 cent=pcos(A.tf@A.c)@pcos(B.tf@B.c).T
 yield 'tfcenter',cent
 C=A.c@B.c.T
 t1=matgram(A.tf,C.clip(min=0),B.tf); t2=matgram(A.tf,C.clip(min=0)**2,B.tf)
 yield 'p1',t1;yield 'p2',t2
 # center token similarity matrix on both document axes before interpolation
 pair=cal(cent)+cal(t1)+cal(t2)
 yield 'mix',pair
 yield 'scaled',cal(t1,'mad')+cal(t2,'mad')
 yield 'hmix',cal(cent,'mad')+cal(t1,'mad')+cal(t2,'mad')
def pilot():
 import sys
 m=Table(sys.argv[1] if len(sys.argv)>1 else 'q2')
 for lang in ('zh-CN','ru','de','ja','es','ar'):
  X,Y,iy,s=pair(lang,n=512)
  A=Side(m,X,'raw');B=Side(m,Y,'raw')
  print(lang,A.E.shape,B.E.shape,flush=True)
  def ev(k,S):
   p=stats(S,iy,True); print(k,np.round(p,3),flush=True)
  for k,S in base(A,B):
   ev(k,S)
  S=cal(S)
  P=sink(S,1)
  ev('sink',P);ev('csls',csls(S));ev('sink3',sink(S,3))
  for kind in ('tf','bow','latent','mixed'):
   G=graph(A,kind);H=graph(B,kind)
   R=G@P@H.T
   for beta in (.25,1,3):ev(kind+str(beta),S+beta*cal(R))
   Q=P
   for it in range(3):
    R=G@Q@H.T
    Q=sink(S+cal(R),1)
   ev(kind+'iter',Q)
if __name__=='__main__':pilot()
'''
SOURCES['noembed.py']=r'''from refine import *
from scipy.stats import rankdata
import sys
class Text:
 def __init__(self,l,analyzer='sub',limit=None):
  self.l=l;self.analyzer=analyzer
 def encode(self,texts,mode):
  rows=[];d={}
  for s in texts:
   s=' '.join(re.sub(r'[^\w]+',' ',s.lower(),flags=re.UNICODE).split())
   if self.analyzer=='word':tokens=s.split()
   else:
    toks=[' '+w+' ' for w in s.split()]
    tokens=[w[j:j+c] for w in toks for c in range(2,5) for j in range(len(w)-c+1)]
    if self.analyzer=='mixed':tokens+=toks
   rows.append([d.setdefault(tok,len(d)) for tok in tokens])
  return rows
 def embs(self,ids):
  return np.zeros((len(ids),1),'float32')
def graphx(A,mode='tf'):
 z=A.tf
 if mode=='tf': z=A.tf
 if mode=='bow': z=spnorm(A.T)
 if mode=='sqrt': z=spnorm(A.T.multiply(np.sqrt(A.idf)))
 if mode=='lsi':z=A.tf
 G=(z@z.T).toarray()
 np.fill_diagonal(G,0)
 if mode=='lsi':
  E,Q=np.linalg.eigh(G)
  G=Q[:, -128:]@(Q[:, -128:]*np.sqrt(E[-128:].clip(min=0))).T
  np.fill_diagonal(G,0)
 return G
def standardize(U):
 Z=np.concatenate([rankdata(U,axis=0), rankdata(U**2,axis=0)],1).astype('float32')
 return (Z-Z.mean(0))/(Z.std(0)+1e-6)
def descriptors(G,A):
 D=np.sqrt(A.L.astype('float32')).reshape(-1,1)
 G1=G.copy()
 out=[D]
 for j in range(3):
  z=np.sort(G1,axis=1)[:,::-1]
  pos=np.array([0,2,6,14,30,62,126,254])
  out.extend([z[:,pos],z.mean(1,keepdims=True),z.std(1,keepdims=True)])
  G1=G1@G
 return standardize(np.concatenate(out,1))
def simplegraph(X,Y,k=12):
 gx,gy=(X/np.linalg.norm(X,axis=1,keepdims=True).clip(min=1e-6),Y/np.linalg.norm(Y,axis=1,keepdims=True).clip(min=1e-6))
 return gx@gy.T
def s0(G,H,A,B):
 F=descriptors(G,A)
 J=descriptors(H,B)
 U=simplegraph(F,J)
 V=-((F**2).sum(1,keepdims=True)+(J**2).sum(1)-2*F@J.T)
 W=-((np.sort(G,axis=1)**2).sum(1,keepdims=True)+(np.sort(H,axis=1)**2).sum(1)-2*np.sort(G,axis=1)@np.sort(H,axis=1).T)
 L=-(rankdata(A.L)[:,None]-rankdata(B.L)[None,:])**2
 return [distance(z).astype('float32') for z in [U,V,W,L]]
def propagate(S,G,H,iy,nit=12,weight=.25,temp=1,nn=0,detail=False,mask=None):
 p=sink(S,1)
 out=[]
 if nn:
  G=G*(G>=np.partition(G,-nn,axis=1)[:,[-nn]]);H=H*(H>=np.partition(H,-nn,axis=1)[:,[-nn]])
 if mask:
  G=G-G.mean(1,keepdims=True);H=H-H.mean(1,keepdims=True)
 G=norm(G);H=norm(H)
 for j in range(nit):
  R=G@p@H.T;R=cal(R,'mad')
  q=sink(weight*S+R,temp)
  p=q
  if j in (0,1,3,7,11,nit-1):out.append(round(np.mean(stats(p,iy)),3))
 return p,out
def pilot():
 for lang in ('zh-CN','ru','de','ja','es','ar'):
  X,Y,iy,s=pair(lang,n=512)
  for analyzer in ('sub','word'):
   A=Side(Text(lang,analyzer),X,'raw');B=Side(Text('en',analyzer),Y,'raw')
   print(lang,analyzer,flush=True)
   for mode in ('tf','sqrt','bow'):
    G=graphx(A,mode);H=graphx(B,mode)
    a,b,c,d=s0(G,H,A,B);S=distance(a+b+c+.25*d)
    print(mode,round(np.mean(stats(sink(S,1),iy)),3),end=' ')
    for nn in (0,12):
     for temp in (1,3):
      q,out=propagate(S,G,H,iy,weight=.2,temp=temp,nn=nn)
      print(nn,temp,out,end=' ',flush=True)
    print()
if __name__=='__main__':pilot()
'''
SOURCES['graph.py']=r'''from noembed import *
from scipy.special import ndtri
def gaussian(U):
 Z=((rankdata(U,axis=0)-.5)/len(U)).astype('float32')
 return ndtri(Z)
def center(G):
 K=G-G.mean(1,keepdims=True)-G.mean(0)+G.mean()
 np.fill_diagonal(K,0)
 return K
def descriptor(G,L):
 # Return empirical ranks of non-local structural fingerprints, plus sentence lengths.
 n=len(G);L=np.array(L,dtype='float32')
 z=np.sort(G,axis=1)[:,::-1]
 cols=np.array([0,1,2,4,8,16,32,64,128])
 Y=[L[:,None],z[:,cols],z.mean(1,keepdims=True),z.std(1,keepdims=True),z[:,:8].mean(1,keepdims=True)]
 # local moments of centered similarity neighborhoods
 G=norm(center(G));A=G.copy()
 for j in range(2):
  A=G@A
  z=np.sort(A,axis=1)[:,::-1]
  Y.extend([z[:,cols],z.mean(1,keepdims=True),z.std(1,keepdims=True),np.diag(A)[:,None]])
 D=gaussian(np.concatenate(Y,1))
 return D
def local(G,D,k=12):
 G=norm(center(G))
 W=np.partition(G,-k,axis=1)[:,[-k]]
 M=np.where(G>=W,G,0)
 return gaussian(M@D)
def seeds(G,H,Lx,Ly):
 x,y=descriptor(G,Lx),descriptor(H,Ly)
 D=distance(x@y.T);E=distance(norm(x)@norm(y).T)
 L=distance(x[:,:1]@y[:,:1].T)
 q=local(G,x);r=local(H,y)
 F=distance(q@r.T)
 Vx=np.sort(G,axis=1);Vy=np.sort(H,axis=1)
 U=distance(Vx@Vy.T)
 return [distance(z) for z in [D+E+U,D+E+U+.5*F,D+E+U+.5*F+.5*L,D+E+.5*L,.5*D+E+L,L]]
def calc(S,G,H,nit=20,prior=.2,temp=3,pre=True,power=1.,defer=.0,centered=False,verbose=False,anneal=False,trace=None):
 if pre:G=center(G);H=center(H)
 if power!=1:
  G=np.sign(G)*abs(G)**power;H=np.sign(H)*abs(H)**power
 G=norm(G);H=norm(H)
 P=sink(S,1)
 for it in range(nit):
  c=temp if not anneal else temp*min(1,(it+2)/6)
  V=G@P@H.T;Q=cal(V,'mad')
  Q=Q+prior*S
  R=sink(Q,c)
  P=defer*P+(1-defer)*R
  if trace is not None:trace.append(P)
 return P
def graph_stats(P,iy):
 return round(float(np.mean(stats(P,iy))),3)
def pilot():
 for lang in ('de','ru','es','ar','zh-CN'):
  X,Y,iy,s=pair(lang,n=512)
  A=Side(Text(lang),X,'raw');B=Side(Text('en'),Y,'raw')
  G=graphx(A);H=graphx(B)
  a,b,c,d=s0(G,H,A,B)
  S=distance(a+b+c+.25*d)
  print(lang,'seed',flush=True)
  SS=[S]+seeds(G,H,A.L,B.L)
  for j,Z in enumerate(SS):
   gains=[graph_stats(sink(Z),iy)]
   for pre in (True,False):
    gains.append(graph_stats(calc(Z,G,H,nit=16,pre=pre),iy))
   print('init',j,gains,flush=True)
  for p in (1.,.75,1.33):
   for t in (2,4):
    gains=[graph_stats(calc(SS[3],G,H,nit=18,power=p,temp=t,prior=pr,anneal=False),iy) for pr in (.2,.5)]
    print('exp',p,t,gains,flush=True)
if __name__=='__main__':pilot()
'''
SOURCES['geom.py']=r'''from graph import *
def textgraph(texts,kind='standard'):
 clean=[' '.join(re.sub('[^\\w]+',' ',s.lower()).split()) for s in texts]
 if kind=='standard':a=Side(Text('x'),clean,'raw');return graphx(a),a.L
 def split(s,k):
  w=s.split(); q=[' '+t+' ' for t in w]
  if k=='w':return w
  if k=='w2':return w+[' '.join(t) for t in zip(w,w[1:])]
  if k=='m':return [t[i:i+n] for t in q for n in (2,3,4) for i in range(len(t)-n+1)]
  if k=='s':return [t[i:i+n] for t in q for n in (2,3,4,5,6) for i in range(len(t)-n+1)]
  if k=='x':return [s[i:i+n] for n in (1,2,3,4) for i in range(len(s)-n+1)]
  if k=='c':return [s[i:i+n] for n in (2,3,4,5) for i in range(len(s)-n+1)]
  if k=='b':return [s[i:i+n] for n in (2,3) for i in range(len(s)-n+1)]
  if k=='u':return [s[i:i+n] for n in (1,2) for i in range(len(s)-n+1)]
  if k=='r':return [t[:i] for t in w for i in (2,3,4,5,6) if len(t)>=i]
  if k=='d':return [z for t in w for z in (t[:4],t[-4:])]
  if k=='p':return [t[:3] for t in q]
 def mk(k):
  toks=[split(s,k) for s in clean];d={}
  ids=np.array([d.setdefault(tok,len(d)) for row in toks for tok in row],dtype='int32')
  L=np.array(list(map(len,toks)))
  mat=sparse.csr_matrix((np.ones(len(ids),'float32'),ids,np.cumsum([0]+L.tolist())),shape=(len(toks),len(d)))
  mat.sum_duplicates()
  df=np.diff(mat.tocsc().indptr).astype('float32');idf=np.log(len(clean)/df)
  z=spnorm(mat.multiply(idf));G=(z@z.T).toarray()
  np.fill_diagonal(G,0)
  return G
 comps=kind.split('+')
 return sum(mk(k) for k in comps)/len(comps),np.array(list(map(len,clean)))
def match(G,H,Lx,Ly,nit=24,pre=True,p=.75,prior=.5,t=4,trace=None):
 S=seeds(G,H,Lx,Ly)[2]
 return calc(S,G,H,nit,prior,t,pre,p,trace=trace)
def pilot():
 for lang in ('ru','de','es','ar','zh-CN'):
  X,Y,iy,s=pair(lang,n=512)
  for kind in ('standard','m','m+w','m+w+s','m+c','m+r','m+p','c','b','x','m+w+r+c'):
   G,Lx=textgraph(X,kind);H,Ly=textgraph(Y,kind)
   tr=[]
   Q=match(G,H,Lx,Ly,nit=24,trace=tr)
   print(lang,kind,round(np.corrcoef(G.flatten(),H[np.ix_(iy.argsort(),iy.argsort())].flatten())[0,1],3),[graph_stats(tr[j-1],iy) for j in (2,6,12,24)],flush=True)
if __name__=='__main__':pilot()
'''
SOURCES['hidden.py']=r'''from geom import *
from scipy.optimize import quadratic_assignment
def transform(K,mode):
 if mode=='raw':
  G=K.copy(); np.fill_diagonal(G,0)
 elif mode=='center':
  G=center(K)
 elif mode=='relu': G=center(K).clip(min=0)
 elif mode=='std':
  Q=K-K.mean(1,keepdims=True)-K.mean(0)+K.mean()
  n=np.sqrt(Q.diagonal().clip(min=1e-5));G=Q/n[:,None]/n
  np.fill_diagonal(G,0)
 elif mode=='stdpos':G=transform(K,'std').clip(min=0)
 elif mode=='squared':G=transform(K,'std').clip(min=0)**2
 elif mode.startswith('top'):
  v=int(mode[3:]);G=transform(K,'std')
  G=np.maximum(G-np.partition(G,-v,axis=1)[:,[-v]],0)
 else:raise KeyError(mode)
 return G
def latent(G,H,mode='stdpos',nit=24,p=.75,prior=.5,t=4,trace=None):
 g=transform(G,mode);h=transform(H,mode)
 la=np.ones(len(g),'float32');lb=np.ones(len(h),'float32')
 S=seeds(g,h,la,lb)[2]
 return calc(S,g,h,nit=nit,power=p,prior=prior,temp=t,trace=trace)
def local_dev():
 root=Path('../../frontier/data')
 rows=json.loads((root/'language2/items.json').read_text())
 ix=np.array([i for i,(sp,l,*a) in enumerate(rows) if sp=='train' and l=='en' and len(a)>1])
 # development only on English train, separately embedded by two Qwen3 checkpoints, no shared model dimensions
 ix=np.random.default_rng(591).choice(ix,384,replace=False)
 yi=np.random.default_rng(888).permutation(len(ix))
 K=norm(np.load(root/'language2/emb4-1.npy')[ix].astype('float32'))
 G=K@K.T
 for sub in ('language2/emb06-1.npy','language1/ouro26-1.npy','language1/ouro26-4.npy'):
  V=norm(np.load(root/sub)[ix[yi]].astype('float32'));H=V@V.T
  print(sub,flush=True)
  for mode in ('raw','center','relu','std','stdpos','squared','top25'):
   tr=[]
   R=latent(G,H,mode,trace=tr)
   print(mode,[graph_stats(tr[j-1],yi) for j in (1,3,6,12,24)],flush=True)
if __name__=='__main__':local_dev()
'''
SOURCES['blind.py']=r'''"""Blind matching and held-out evaluation. All matcher inputs are aggregate graphs and lengths."""
from hidden import *
import csv,hashlib
LANGS='de es ru fr it pt nl pl tr ar ja zh-CN ko hi he id'.split()
def features(x):
 k='x' if np.median([s.strip().count(' ') for s in x])==0 else 'm+r'
 return textgraph(x,k)
def graph_seed(G,H,Lx,Ly):
 return seeds(G,H,Lx,Ly)[2]
def align(S,G,H,nit=24,trace=None):
 return calc(S,G,H,nit=nit,pre=True,power=.75,prior=.5,temp=4,trace=trace)
def blind(G,H,Lx=None,Ly=None):
 if Lx is None:Lx=np.ones(len(G))
 if Ly is None:Ly=np.ones(len(H))
 return align(graph_seed(G,H,Lx,Ly),G,H)
def datasets(l,ix,overlap=1.,n=512):
 xx=read('massive',l,'test');yy=read('massive','en','test')
 assert [z['id'] for z in xx]==[z['id'] for z in yy]
 ids=np.array([z['id'] for z in yy],int)
 assert len(np.unique(ids))==len(ids)
 base=np.random.default_rng(8329).permutation(len(yy))
 n_common=int(round(n*overlap));s=base[ix*n:(ix+1)*n]
 assert len(s)==n
 u=s.copy();v=np.r_[s[:n_common],base[3*n:3*n+n-n_common]]
 i=np.random.default_rng(1712+ix).permutation(u)
 j=np.random.default_rng(5996+ix).permutation(v)
 return [xx[k]['text'] for k in i],[yy[k]['text'] for k in j],ids[i],ids[j]
def assignment(S):
 i,j=linear_sum_assignment(-S)
 out=np.zeros_like(S,dtype='float32');out[i,j]=1
 return out
def structural(G,H,Lx,Ly):
 S=graph_seed(G,H,Lx,Ly)
 # standardized graph profile similarity before iteration
 yield 'seed',sink(S)
 yield 'seed_opt',assignment(S)
 yield 'propagate',align(S,G,H)
def diagnostic(G,H,Lx,Ly):
 # Monotone length only, 2-Wasserstein structural distances and lengthless system
 X=np.sort(G,axis=1);Y=np.sort(H,axis=1)
 yield 'sorted_opt',assignment(X@Y.T)
 yield 'length_opt',assignment(-(rankdata(Lx)[:,None]-rankdata(Ly)[None,:])**2)
 yield 'graphonly',blind(G,H)
 # normalized Sinkhorn relaxed quadratic assignment, no reinforcement term, uniform initialization
 P=sink(np.zeros_like(G));A=norm(G);B=norm(H)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 yield 'qap',P
 # same raw graphs as above, initialized by the actual structural features
 S=graph_seed(G,H,Lx,Ly)
 P=sink(S)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 yield 'qap_seed',P
def evaluate(name,S,X,Y,stow):
 assert np.isfinite(S).all()
 p=S.argmax(1);q=S.argmax(0);sx=np.isin(X,Y);sy=np.isin(Y,X)
 assert sx.sum()==sy.sum()
 s=S[np.arange(len(X)),p];t=S[q,np.arange(len(Y))]
 stow[name+'_left']=p.astype('int32');stow[name+'_right']=q.astype('int32');stow[name+'_conf1']=s;stow[name+'_conf2']=t
 left=int((X==Y[p]).sum());right=int((Y==X[q]).sum())
 n=int(sx.sum())
 return dict(method=name,n=n,left=left,right=right,score=(left+right)/(2*n))
def compute(l,i,r,diagnose=False):
 x,y,u,v=datasets(l,i,r)
 G,L=features(x);H,M=features(y);stow=dict(source=u,target=v)
 rows=[]
 runs=[structural(G,H,L,M)]
 if diagnose:runs+=[diagnostic(G,H,L,M)]
 for methods in runs:
  for name,S in methods:
   row=evaluate(name,S,u,v,stow)
   rows.append(dict(language=l,cohort=i,overlap=r,**row))
 root=Path('results/blind');root.mkdir(exist_ok=True,parents=True)
 stem=root/(l+'_'+str(i)+'_'+str(r))
 np.savez_compressed(str(stem)+'.npz',**stow)
 Path(str(stem)+'.json').write_text(json.dumps(rows,indent=2))
 print(l,i,r,' '.join(a['method']+'='+str(round(a['score'],3)) for a in rows),flush=True)
 return rows
if __name__=='__main__':
 for i in range(3):
  for r in (1.,.8):
   for l in LANGS:
    compute(l,i,r,i==0 and r==1.)
'''
SOURCES['comparators.py']=r'''"""Entropic GW (Alvarez-Melis & Jaakkola, 2018, Algorithm 1) and FAQ.
No coordinate alignment or seed pairs. Same graph preprocessing, no graph whitening.
"""
from blind import *
def transport(C,loops=128,eps=1e-4):
 # Marginals are 1 for P=n*Gamma. Row/column shifts do not change the
 # converged matrix. Use float64 to keep sharp but finite kernels.
 C=C-C.max(axis=1,keepdims=True)
 C=C-C.max(axis=0,keepdims=True)
 K=np.exp(C.clip(min=-650))
 b=np.ones(len(C),dtype='float64')
 for i in range(loops):
  a=1./(K@b); b=1./(K.T@a)
  if i%8==7:
   err=float(np.max(np.abs(a*(K@b)-1)))
   if err<eps:break
 P=a[:,None]*K*b[None,:]
 assert np.isfinite(P).all()
 return P,err
def gw(G,H,lam=5e-5,init=None,nit=24,tol=1e-5,stats=None):
 # In the paper the cost equals f_i + g_j - 2*Cs @ Gamma @ Ct.T.
 # The terms f_i+g_j are eliminated by Sinkhorn's marginal constraints.
 # Our representation P=n Gamma, with n items on either side.
 n=len(G);A=G.astype(np.float64);B=H.astype(np.float64)
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 P=np.ones_like(A)/n if init is None else init.astype('float64')
 for i in range(nit):
  Q,err=transport((2/(n*lam))*(A@P@B.T))
  delta=np.linalg.norm(P-Q)/np.linalg.norm(Q)
  P=Q
  if delta<tol:break
 if stats is not None:stats.update(outer=i+1,rowerr=err,delta=float(delta))
 return P
def vmap(C):
 # Artetxe et al. ACL 2018, seed dictionary from sorted spectral
 # profiles, after length normalization and global centering.
 K=C.copy().astype('float64');np.fill_diagonal(K,1.)
 K=K-K.mean(0)-K.mean(1,keepdims=True)+K.mean()
 s=np.sqrt(np.clip(np.diag(K),1e-8,None)); K=K/s[:,None]/s
 e,U=np.linalg.eigh(K)
 R=(U*np.sqrt(e.clip(min=0)))@U.T
 return pcos(norm(np.sort(R,axis=1)))
def faq(G,H):
 A=G.astype('float64');B=H.astype('float64')
 # Blank diagonals avoid self-reinforcing FAQ. Constant diagonal is
 # irrelevant for permutations, but changes the continuous relaxation.
 r=quadratic_assignment(A,B,method='faq',options=dict(maximize=True,P0='barycenter',maxiter=30,tol=.03,shuffle_input=False,rng=514))
 return np.eye(len(G),dtype='float32')[r.col_ind]
def prep(dev,l):
 if dev:
  x,y,j,s=pair(l,n=512)
  u=s;v=s[j]
 else:x,y,u,v=datasets(l,0,1.0)
 G,L=features(x);H,M=features(y)
 return G,H,L,M,u,v,x,y
def select():
 rows=[];stats=[]
 for l in ['de','es','ru','ar','zh-CN','ja']:
  G,H,L,M,u,v,_,_=prep(True,l)
  q=sink(graph_seed(G,H,L,M))
  for seeded in (0,1):
   for lam in (1e-5,5e-5,1e-4,2e-4,5e-4):
    meta=dict(language=l,seeded=seeded,lam=lam)
    P=gw(G,H,lam,q if seeded else None,stats=meta)
    scores=evaluate('gw',P,u,v,{})
    scores2=evaluate('hungarian',assignment(P),u,v,{})
    meta.update(score=scores['score'],score_opt=scores2['score'])
    rows.append(meta); print(meta,flush=True)
 with open('results/gw_dev.json','w') as f:json.dump(rows,f,indent=2)
def selection():
 rows=json.loads(Path('results/gw_dev.json').read_text())
 def pick(seeded):
  sub=[r for r in rows if r['seeded']==seeded]
  return max(sorted(set(r['lam'] for r in sub)),key=lambda l:np.mean([r['score'] for r in sub if r['lam']==l]))
 return pick(0),pick(1)
def run_tests():
 best,best2=selection()
 print('selected',best,best2,flush=True)
 root=Path('results/gw');root.mkdir(exist_ok=True,parents=True)
 for l in LANGS:
  G,H,L,M,u,v,x,y=prep(False,l)
  a=b=None
  arrays=dict(source=u,target=v); rows=[]
  for name,lam,init in [('gw',best,None),('gw_warm',best2,sink(graph_seed(G,H,L,M)))]:
   meta={'lam':lam}
   P=gw(G,H,lam,init,stats=meta)
   for nm,V in [(name,P),(name+'_opt',assignment(P))]:
    rows.append(dict(language=l,**meta,**evaluate(nm,V,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('faq',faq(G,H),u,v,arrays)))
  vec=csls(vmap(G)@vmap(H).T,10)
  rows.append(dict(language=l,**evaluate('vecmap_init',vec,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('vecmap_init_opt',assignment(vec),u,v,arrays)))
  # Cross-character comparator, intentionally relaxed information.
  from sklearn.feature_extraction.text import CountVectorizer
  C=CountVectorizer(analyzer='char_wb',ngram_range=(2,4),dtype=np.float32)
  T=C.fit_transform(x+y)
  class Ay:
   def __init__(self,Z):
    self.T=Z;self.L=np.asarray(Z.sum(1)).reshape(-1);self.ids=np.arange(Z.shape[1])
    df=np.diff(Z.tocsc().indptr)
    self.idf=np.log((len(x)+1)/(df+1))
  raw=lexical(Ay(T[:len(x)]),Ay(T[len(x):]))
  rows.append(dict(language=l,**evaluate('bm25',raw,u,v,arrays)))
  rows.append(dict(language=l,**evaluate('bm25_opt',assignment(raw),u,v,arrays)))
  print(l,[(r['method'],round(r['score'],4)) for r in rows],flush=True)
  np.savez_compressed(root/(l+'.npz'),**arrays)
  (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 if 'dev' in sys.argv:select()
 if 'test' in sys.argv:run_tests()
'''
SOURCES['stabilized.py']=r'''"""Numerical audit of the entropic GW and convex kernelized sorting controls."""
from comparators import *
from scipy.optimize import minimize
def balance(S,b0=None):
 # Solve the smooth semi-dual over column potentials, with row potentials
 # eliminated exactly. Matrix scaling and this minimization have the same
 # optimality conditions. Keep a warm start through outer updates.
 A=S-S.max(1,keepdims=True)
 B=A.max(0);A=A-B[None,:]
 K=np.exp(A.clip(min=-650))
 def target(w):
  h=w-np.max(w)
  v=np.exp(h.clip(min=-650))
  z=K@v
  if z.min()<1e-290:
   from scipy.special import logsumexp
   logs=A+w[None,:];lz=logsumexp(logs,axis=1)
   return float((lz-w).sum()),np.exp(logs-lz[:,None]).sum(0)-1
  return float((np.log(z)-h).sum()),v*(K.T@(1/z))-1
 w=np.zeros(len(S)) if b0 is None else b0+B
 w=w-w.mean()
 res=minimize(target,w,jac=True,method='L-BFGS-B',options=dict(gtol=1e-7,ftol=1e-14,maxiter=300,maxcor=10))
 z=A+res.x[None,:];Q=np.exp(z-z.max(1,keepdims=True))
 Q/=Q.sum(1,keepdims=True)
 new=res.x-B
 return Q,float(np.max(abs(Q.sum(0)-1))),new-new.mean(),int(res.nit)
def exact(G,H,lam=2e-4,init=None,mx=40):
 n=len(G);A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 P=np.ones_like(A)/n if init is None else init.astype('float64')
 b=None;stats=[];end=None
 for i in range(mx):
  Q,err,b,steps=balance((2/(n*lam))*(A@P@B.T),b)
  assert np.isfinite(Q).all()
  delta=float(np.linalg.norm(P-Q)/np.linalg.norm(Q))
  stats.append([err,delta,steps]);P=Q
  if i+1==24:end=P.copy()
  if delta<1e-5 and err<1e-4:break
 return P,dict(lambda_fixed=lam,outer=i+1,max_outer_residual=max(x[0] for x in stats),final_residual=err,delta=delta,inner=sum(x[2] for x in stats)),(P if end is None else end)
def cksfun(A,B,V,c=10):
 P=V.reshape(A.shape)
 err=A@P-P@B
 r=P.sum(1)-1; q=P.sum(0)-1
 val=np.square(err).sum()+c*(r@r+q@q)
 grad=2*(A.T@err-err@B.T+c*(r[:,None]+q[None,:]))
 return val,grad.ravel()
def cks(G,H,mx=300):
 # Djuric et al. AAAI 2012 equation (7). Identical objective,
 # bound-constrained quasi-Newton solver in place of trust region.
 A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 x=np.ones(A.size,'float64')/len(A)
 fun=lambda u:cksfun(A,B,u)
 start=fun(x)[0]
 res=minimize(fun,x,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(x),options=dict(gtol=1e-7,ftol=1e-7,maxiter=mx,maxcor=8))
 P=res.x.reshape(A.shape)
 return P,dict(steps=int(res.nit),loss=float(res.fun),initial=float(start),stopped=bool(res.success),status=res.message,margin=float(max(abs(P.sum(1)-1).max(),abs(P.sum(0)-1).max())))
def audit():
 z=np.random.default_rng(411)
 A=norm(z.standard_normal((10,7)));B=norm(z.standard_normal((10,8)))
 A=A@A.T;B=B@B.T;v=z.random(100)*.3;g=cksfun(A,B,v)[1]
 d=np.array([(cksfun(A,B,v+1e-5*u)[0]-cksfun(A,B,v-1e-5*u)[0])/2e-5 for u in np.eye(100)])
 assert np.max(abs(g-d))<2e-7
 C=z.standard_normal((16,16))*3
 P,e,_,_=balance(C)
 Q,_=transport(C,1024,1e-12)
 assert np.max(abs(P-Q))<1e-6
 print('gradient residual',np.max(abs(g-d)),'balancing agreement',np.max(abs(P-Q)),flush=True)
def experiment(l,mode):
 G,H,L,M,u,v,x,y=prep(False,l)
 root=Path('results/')/mode;root.mkdir(exist_ok=True,parents=True)
 rows=[];arrs={'source':u,'target':v}
 tic=time.perf_counter()
 def add(k,P,meta):
  rows.append(dict(language=l,**meta,**evaluate(k,P,u,v,arrs)))
  print(k,l,round(rows[-1]['score'],4),round(time.perf_counter()-tic,2),meta,flush=True)
 if mode=='stable':
  for seeded,lam in enumerate(selection()):
   P,meta,V=exact(G,H,lam,sink(graph_seed(G,H,L,M)) if seeded else None)
   name='gw_stable_warm' if seeded else 'gw_stable'
   add(name,P,meta);add(name+'_opt',assignment(P),meta);add(name+'_24',V,meta)
 else:
  P,meta=cks(G,H)
  add('cks_raw',P,meta);add('cks',assignment(P),meta)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
 np.savez_compressed(root/(l+'.npz'),**arrs)
if __name__=='__main__':
 audit()
 for lang in LANGS:
  for mode in ('stable','cks'):
   if mode in sys.argv and not (Path('results')/mode/(lang+'.json')).exists():experiment(lang,mode)
'''
SOURCES['convex.py']=r'''"""ADMM re-solve of Djurić et al. AAAI 2012 Eq. 7 for a converged CKS comparator.

Splitting X=Y leaves the nonnegative constraint on Y and the quadratic objective
on X. In the two eigenspaces of G,H the smooth step has a diagonal operator and
a rank-2n update, solved by a cached 2n block Cholesky factor.
"""
from stabilized import *
from scipy.linalg import cho_factor,cho_solve
class Smooth:
 def __init__(self,A,B,rho=2.,c=10):
  self.rho=rho
  e,U=np.linalg.eigh(A);f,V=np.linalg.eigh(B)
  a=U.sum(0);b=V.sum(0);n=len(e)
  D=1/((e[:,None]-f[None,:])**2+rho)
  C=np.zeros((2*n,2*n))
  C[:n,n:]=D*a[:,None]*b
  C[n:,:n]=C[:n,n:].T
  np.fill_diagonal(C,np.r_[D@(b*b),D.T@(a*a)]+1/c)
  self.U=U;self.V=V;self.D=D
  self.a=a;self.b=b
  self.M=cho_factor(C,check_finite=False)
 def step(self,Z):
  U,V,a,b,D=self.U,self.V,self.a,self.b,self.D
  X=(U.T@Z@V)*(self.rho*D)
  y=np.r_[a-X@b,b-X.T@a]
  p,q=np.split(cho_solve(self.M,y,check_finite=False),2)
  X+=D*(p[:,None]*b+a[:,None]*q)
  return U@X@V.T
def solve_cks(G,H,mx=10000,rho=2.,alpha=1.6,silent=True):
 t0=time.process_time()
 A=G.astype('float64');B=H.astype('float64')
 np.fill_diagonal(A,1);np.fill_diagonal(B,1)
 solver=Smooth(A,B,rho=rho)
 Y=np.ones_like(A)/len(A);U=np.zeros_like(A)
 fun=lambda q:cksfun(A,B,q)
 start=fun(Y)[0];prev=start;stable=0
 for k in range(1,mx+1):
  X=solver.step(Y-U)
  current=alpha*X+(1-alpha)*Y
  Z=np.maximum(current+U,0)
  U+=current-Z
  if k%20==0 or k==mx:
   val,g=fun(Z);res=np.linalg.norm(np.minimum(Z,g.reshape(Z.shape)))
   pri=np.linalg.norm(X-Z);dual=rho*np.linalg.norm(Z-Y)
   if not silent and (k<=100 or k%100==0 or k==mx):
    print(k,'cost/KKT/r/s/cpu',*(round(float(x),8) for x in (val,res,pri,dual,time.process_time()-t0)),flush=True)
   ok=(abs(val-prev)<1e-6 and res<5e-4 and pri<5e-5 and dual<5e-5)
   stable=stable+1 if ok else 0
   prev=val
   if stable==2:break
  Y=Z
 return Z,dict(steps=k,loss=float(val),initial=float(start),stopped=stable==2,rho=rho,alpha=alpha,kkt=float(res),primal=float(pri),dual=float(dual),margin=float(max(abs(Z.sum(1)-1).max(),abs(Z.sum(0)-1).max())),cpu=time.process_time()-t0)
def verify():
 rng=np.random.default_rng(551)
 A=norm(rng.normal(size=(11,13)));A=A@A.T
 B=norm(rng.normal(size=(11,10)));B=B@B.T
 rho=1.7;Z=rng.standard_normal(A.shape)
 Q=Smooth(A,B,rho).step(Z);der=cksfun(A,B,Q)[1].reshape(Q.shape)
 residual=np.max(abs(der+2*rho*(Q-Z)))
 assert residual<1e-8
 Y,stats=solve_cks(A,B)
 Y2,st2=cks(A,B,mx=900)
 assert stats['loss']<=st2['loss']+1e-6 and stats['stopped']
 print('verified',residual,stats['loss'],st2['loss'],flush=True)
def experiment(l):
 G,H,L,M,u,v,x,y=prep(False,l)
 root=Path('results/convex');root.mkdir(exist_ok=True,parents=True)
 rows=[];arrs={'source':u,'target':v}
 P,meta=solve_cks(G,H)
 for k,V in [('convex_raw',P),('convex',assignment(P))]:
  rows.append(dict(language=l,**meta,**evaluate(k,V,u,v,arrs)))
  print(k,l,round(rows[-1]['score'],4),meta,flush=True)
 np.savez_compressed(root/(l+'.npz'),**arrs)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 verify()
 if 'dev' in sys.argv:
  G,H,*_=prep(True,'ru')
  print(solve_cks(G,H,mx=1400,silent=False)[1],flush=True)
 if 'test' in sys.argv:
  for lang in LANGS:
   if not (Path('results/convex')/(lang+'.json')).exists():experiment(lang)
'''
SOURCES['goat.py']=r'''"""Zero-anchor GOAT for symmetric graphs, Marchisio et al. EMNLP 2022.
Independent numerical implementation, using a matrix-vector Sinkhorn solve.
Compare https://github.com/neurodata/goat/blob/45a473a85c57a49e95b74e063c233b8d025b1332/pkg/pkg/gmp/qapot.py#L443-L509
"""
from stabilized import *
def similarity(G,kind):
 A=G.astype('float64')
 if kind=='adj':return A
 np.fill_diagonal(A,1)
 if kind=='centered':
  A=A-A.mean(0)-A.mean(1,keepdims=True)+A.mean()
  n=np.sqrt(np.clip(np.diag(A),1e-9,None));A=A/n[:,None]/n
 return .5*(A+A.T)
def lot(D,reg=500):
 # Uniform marginals of one per vertex. A single global exponential shift
 # avoids overflow and leaves the scaled transport unchanged.
 V=D*(reg/max(1e-10,np.max(np.abs(D))))
 K=np.exp((V-V.max()).clip(min=-650))
 u=np.ones(len(D))/len(D)
 for k in range(500):
  v=1./(K.T@u)
  u=1./(K@v)
  if k%10==0 and np.linalg.norm(v*(K.T@u)-1)<1e-9:break
 P=u[:,None]*K*v
 assert np.isfinite(P).all()
 return P,k+1,float(np.max(abs(P.sum(0)-1)))
def line(A,B,P,Q):
 # f(X)=<X,A X B>. For X=Q+t(P-Q), the variable part is a t² + b t.
 R=P-Q;AR=A@R
 a=float((AR*(R@B)).sum());b=float(2*(AR*(Q@B)).sum())
 if a<0:return float(np.clip(-b/(2*a),0,1))
 return float(a+b>0)
def goat(A,B,init=None):
 n=len(A);x=np.ones_like(A)/n if init is None else init
 errors=[];tot=0
 for k in range(30):
  P,t,err=lot(2*(A@x@B));errors.append(err);tot+=t
  b=line(A,B,x,P)
  Y=b*x+(1-b)*P
  delta=float(np.linalg.norm(Y-x)/np.sqrt(n));x=Y
  if delta<.03:break
 return x,dict(steps=k+1,total_scaling=tot,final_step=delta,max_residual=max(errors),final_residual=float(abs(x.sum(0)-1).max()))
def validate():
 rng=np.random.default_rng(35832)
 A=rng.normal(size=(8,8));A=A+A.T;B=rng.normal(size=(8,8));B=B+B.T
 for i in range(10):
  P=balance(rng.standard_normal(A.shape))[0]
  Q=balance(rng.standard_normal(A.shape))[0]
  b=line(A,B,P,Q)
  f=lambda x:((A@x@B)*x).sum()
  assert f(b*P+(1-b)*Q)>=max(f(t*P+(1-t)*Q) for t in np.linspace(0,1,1001))-1e-8
 D=rng.standard_normal((16,16));P,_,err=lot(D,reg=8)
 assert err<1e-7 and np.max(abs(P-balance(D*8/np.max(abs(D)))[0]))<1e-6
 print('symmetric line search and scaling checks passed',flush=True)
def run(l,root):
 G,H,L,M,u,v,*_=prep(False,l)
 warm,err,*_=balance(graph_seed(G,H,L,M).astype('float64'))
 assert err<1e-4
 rows=[];arrs=dict(source=u,target=v)
 for kind in ('raw','adj','centered'):
  A=similarity(G,kind);B=similarity(H,kind)
  for idx,init in enumerate((None,warm)):
   name='goat_'+kind+('_warm' if idx else '')
   P,meta=goat(A,B,init)
   row=dict(language=l,**meta,**evaluate(name,assignment(P),u,v,arrs))
   rows.append(row);print(row,flush=True)
 np.savez_compressed(root/(l+'.npz'),**arrs)
 (root/(l+'.json')).write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 validate()
 root=Path('results/goat');root.mkdir(exist_ok=True,parents=True)
 for l in LANGS:
  if not (root/(l+'.json')).exists():run(l,root)
'''
SOURCES['tuned.py']=r'''"""Re-run the same GW regularization selection with stabilized marginal solving."""
from stabilized import *
DEV_LANGS='de es ru ar zh-CN ja'.split()
GRID=(1e-5,5e-5,1e-4,2e-4,5e-4)
DEV=Path('results/tuned_validation');OUT=Path('results/tuned')
for root in (DEV,OUT):root.mkdir(exist_ok=True,parents=True)
def trial(G,H,L,M,lam,warm):
 init=sink(graph_seed(G,H,L,M)) if warm else None
 return exact(G,H,lam,init,mx=40)[:2]
def validate():
 for l in DEV_LANGS:
  G,H,L,M,u,v,*_=prep(True,l)
  for seed in (0,1):
   for j,lam in enumerate(GRID):
    p=DEV/f'{l}_{seed}_{j}.json'
    if p.exists():continue
    V,stats=trial(G,H,L,M,lam,seed)
    row=dict(language=l,seed=seed,lam=lam,**stats,score=evaluate('direct',V,u,v,{})['score'],score_opt=evaluate('projected',assignment(V),u,v,{})['score'])
    p.write_text(json.dumps(row,indent=2));print(row,flush=True)
def pick():
 rows=[json.loads(p.read_text()) for p in DEV.glob('*.json')]
 assert len(rows)==len(DEV_LANGS)*len(GRID)*2
 vals=[]
 for s in (0,1):
  vals.append([float(np.mean([r['score'] for r in rows if r['lam']==lam and r['seed']==s])) for lam in GRID])
 chosen=tuple(GRID[np.argmax(v)] for v in vals)
 print('validation direct scores',vals,'chosen',chosen,flush=True)
 return chosen
def test():
 choices=pick()
 for l in LANGS:
  k=OUT/(l+'.json')
  if k.exists():continue
  G,H,L,M,u,v,*_=prep(False,l)
  arr=dict(source=u,target=v);rows=[]
  for seed,lam in enumerate(choices):
   name='gw_tuned'+('_warm' if seed else '')
   old=name.replace('_tuned','_stable')
   reuse=Path('results/stable')/(l+'.json')
   if lam==selection()[seed] and reuse.exists():
    with np.load(reuse.with_suffix('.npz')) as z:
     assert np.array_equal(u,z['source']) and np.array_equal(v,z['target'])
     for suffix in ('','_opt'):
      rows.append(dict(next(x for x in json.loads(reuse.read_text()) if x['method']==old+suffix),method=name+suffix))
      for tag in ('_left','_right','_conf1','_conf2'):arr[name+suffix+tag]=z[old+suffix+tag]
   else:
    V,stats=trial(G,H,L,M,lam,seed)
    for m,P in ((name,V),(name+'_opt',assignment(V))):rows.append(dict(language=l,**stats,**evaluate(m,P,u,v,arr)))
  print(l,[(x['method'],x['score']) for x in rows],flush=True)
  np.savez_compressed(k.with_suffix('.npz'),**arr)
  k.write_text(json.dumps(rows,indent=2))
if __name__=='__main__':
 if 'dev' in sys.argv:validate()
 if 'test' in sys.argv:test()
'''
SOURCES['ablate.py']=r'''"""One-factor ablations with a fixed iteration budget."""
from blind import *
def changes(S,G,H):
 for mode in ('standard','no_center','power_one','global_scale','no_prior','no_init','rows_only'):
  def build(T):
   if mode!='no_center':T=center(T)
   if mode!='power_one':T=np.sign(T)*abs(T)**.75
   return norm(T)
  A=build(G);B=build(H)
  P=np.ones_like(G)/len(G) if mode=='no_init' else sink(S)
  for step in range(1,49 if mode=='standard' else 25):
   Z=A@P@B.T
   Q=distance(Z) if mode=='global_scale' else cal(Z,'mad')
   if mode!='no_prior':Q+=.5*S
   if mode=='rows_only':
    z=np.exp(((Q-Q.max(1,keepdims=True))*4).clip(-50,0))
    P=z/z.sum(1,keepdims=True)
   else:P=sink(Q,4)
   if mode=='standard':
    if step in (1,2,4,8,12,16,24,32,48):yield 'step'+str(step),P
   elif step==24:yield 'ablate_'+mode,P
'''
SOURCES['run_controls.py']=r'''"""Reproducible high-precision controls. Run via kaggle_controls.py or locally."""
from pathlib import Path
import tempfile,hashlib,time,sys,os,json,gzip,concurrent.futures,shutil,multiprocessing as mp
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','RAYON_NUM_THREADS'):
 os.environ[key]='1'
import numpy as np
from blind import *
import ablate,stabilized,tuned,goat,convex
def subgraph(l,dev,n,cohort=0):
 if dev:
  x,y,j,u=pair(l,n=n)
  v=u[j]
 elif cohort==0 and n==512:
  x,y,u,v=datasets(l,0,1.0)
 else:
  X=read('massive',l,'test');Y=read('massive','en','test')
  ids=np.array([int(a['id']) for a in X]);assert np.array_equal(ids,np.array([int(a['id']) for a in Y]))
  base=np.random.default_rng(8329).permutation(len(Y))[cohort*512:cohort*512+n]
  a=np.random.default_rng(204655+cohort).permutation(base)
  b=np.random.default_rng(571903+cohort).permutation(base)
  x=[X[j]['text'] for j in a];y=[Y[j]['text'] for j in b];u=ids[a];v=ids[b]
 assert len(set(u)&set(v))==n==len(x)==len(y)
 G,L=features(x);H,M=features(y)
 return G,H,L,M,u,v
def devtask(t):
 n,l,s,lam,smoke=t
 G,H,L,M,u,v=subgraph(l,True,n)
 init=sink(graph_seed(G,H,L,M)) if s else None
 P,meta,_=stabilized.exact(G,H,lam=lam,init=init,mx=2 if smoke else 40)
 return dict(language=l,seed=s,lam=lam,size=n,**meta,score=evaluate('direct',P,u,v,{})['score'],score_opt=evaluate('projected',assignment(P),u,v,{})['score'])
def selection(n,rows,grid):
 return [max(grid,key=lambda lam:np.mean([z['score'] for z in rows if z['size']==n and z['seed']==s and z['lam']==lam])) for s in (0,1)]
def testtask(t):
 lang,n,cohort,choices,smoke=t
 G,H,L,M,u,v=subgraph(lang,False,n,cohort)
 arrays=dict(source=u,target=v);rows=[];tic=time.perf_counter()
 root=Path('results')/('extra'+str(n)+'_'+str(cohort))
 root.mkdir(exist_ok=True,parents=True)
 def append(k,P,meta=None):
  meta={} if meta is None else meta
  row=dict(language=lang,size=n,cohort=cohort,**meta,**evaluate(k,P,u,v,arrays))
  rows.append(row)
 S=graph_seed(G,H,L,M)
 append('propagate',align(S,G,H))
 append('graphonly',blind(G,H))
 A=norm(G);B=norm(H);P=sink(S)
 for _ in range(24):P=sink(distance(A@P@B.T),4)
 append('qap_seed',P)
 if (n==512 and cohort==0) or smoke:
  for name,Q in ablate.changes(S,G,H):
   append(name,Q)
   if name=='step24':assert np.array_equal(arrays['step24_left'],arrays['propagate_left'])
 for s,lam in enumerate(choices):
  V,meta,_=stabilized.exact(G,H,lam=lam,init=sink(S) if s else None,mx=2 if smoke else 40)
  key='gw_tuned'+('_warm' if s else '')
  append(key,V,meta);append(key+'_opt',assignment(V),meta)
 warm,err,*_=stabilized.balance(S.astype('float64'))
 if err>=1e-4:print('warm marginal residual',lang,err,flush=True)
 for kind in ('raw','adj','centered'):
  A=goat.similarity(G,kind);B=goat.similarity(H,kind)
  for s,init in enumerate((None,warm)):
   P,meta=goat.goat(A,B,init)
   append('goat_'+kind+('_warm' if s else ''),assignment(P),meta)
 P,meta=convex.solve_cks(G,H,mx=20 if smoke else 10000)
 append('convex_raw',P,meta);append('convex',assignment(P),meta)
 np.savez_compressed(root/(lang+'.npz'),**arrays)
 (root/(lang+'.json')).write_text(json.dumps(rows,indent=2))
 return dict(language=lang,size=n,cohort=cohort,seconds=time.perf_counter()-tic,cks_steps=meta['steps'],cks_stopped=meta['stopped'])
def run(smoke=False,workers=4):
 tic=time.perf_counter()
 import fetch
 from importlib.metadata import version
 langs=LANGS if not smoke else ['de']
 validation=tuned.DEV_LANGS if not smoke else ['de']
 sizes=[(512,0),(256,0),(512,2)] if not smoke else [(144,0)]
 grid=tuned.GRID if not smoke else [2e-4]
 parts=[(l,'test') for l in ['en']+langs]+[(l,'validation') for l in ['en']+validation]
 def get(z):
  l,sp=z
  for i in range(5):
   try:
    rows=read('massive',l,sp);assert len(rows)==(2974 if sp=='test' else 2033)
    p=fetch.P/f'massive-{l}-{sp}.json.gz'
    return p.name,hashlib.sha256(p.read_bytes()).hexdigest()
   except Exception:
    if i==4:raise
    time.sleep(2**i)
 with concurrent.futures.ThreadPoolExecutor(4) as threads:hashes=dict(threads.map(get,parts))
 manifest=dict(python=sys.version,versions={m:version(m) for m in ['numpy','scipy','tokenizers','requests']},hashes=hashes,workers=workers,smoke=smoke)
 print('inputs checked',manifest['versions'],len(hashes),flush=True)
 stabilized.audit();goat.validate();convex.verify()
 with mp.get_context('fork').Pool(workers) as pool:
  dev=[(n,l,s,lam,smoke) for n in sorted(set(k for k,_ in sizes)) for l in validation for s in (0,1) for lam in grid]
  rows=[]
  for i,z in enumerate(pool.imap_unordered(devtask,dev),1):
   rows.append(z)
   if i%10==0:print('validation',i,len(dev),round(time.perf_counter()-tic,1),flush=True)
  rows.sort(key=lambda z:(z['size'],z['language'],z['seed'],z['lam']))
  path=Path('results');path.mkdir(exist_ok=True)
  (path/'extra_validation.json').write_text(json.dumps(rows,indent=2))
  chosen={str(n):selection(n,rows,grid) for n,_ in sizes};manifest['selected']=chosen
  print('selected',chosen,flush=True)
  test=[(l,n,c,chosen[str(n)],smoke) for n,c in sizes for l in langs]
  report=[]
  for i,z in enumerate(pool.imap_unordered(testtask,test),1):
   report.append(z);print('control',i,len(test),z,round(time.perf_counter()-tic,1),flush=True)
 manifest['test_runtime']=report;manifest['seconds']=time.perf_counter()-tic
 (Path('results')/'extra_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':run('smoke' in sys.argv,int(os.environ.get('CONTROL_WORKERS',1)))
'''

def main():
 output=Path.cwd()
 smoke='smoke' in sys.argv
 workers=int(os.environ.get('CONTROL_WORKERS',1 if smoke else 4))
 with tempfile.TemporaryDirectory() as loc:
  root=Path(loc)
  (root/'data').mkdir()
  if smoke:
   for lang in ('de','en'):
    for split in ('test','validation'):
     p=output/'data'/f'massive-{lang}-{split}.json.gz'
     if p.exists():shutil.copyfile(p,root/'data'/p.name)
  for filename,text in SOURCES.items():
   (root/filename).write_text(text)
  sys.path.insert(0,str(root))
  try:
   os.chdir(root)
   import run_controls
   run_controls.run(smoke=smoke,workers=workers)
   info={k:hashlib.sha256(v.encode()).hexdigest() for k,v in SOURCES.items()}
   (root/'results'/'extra_sources.json').write_text(json.dumps(info,indent=2))
   out=output/('massive_controls_smoke' if smoke else 'massive_controls')
   p=Path(shutil.make_archive(str(out),'zip',root/'results'))
   print('saved',p.name,p.stat().st_size,flush=True)
  finally:
   os.chdir(output)
if __name__=='__main__':main()
