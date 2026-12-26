"""Deterministic token packing. Query labels are not inputs to the window selector."""
from collections import Counter,defaultdict
import functools,hashlib,math,re
import numpy as np
from bridge import QueryPrior,select,Z,bm25
from pathlib import Path
from tokenizers import Tokenizer
TOP=4
POLICIES=('lex','old','bridge')
VARIANTS=('pack','one','random','masked')

def documents(texts,queries,old,new_queries,paid):
 """Generate initial rankings. The only fresh document parameter is the paid 2% slice."""
 a=select(old,2,444091)
 assert paid.shape==(len(a),new_queries.shape[1])
 b=bm25(texts,queries)
 prior=QueryPrior(old,b)
 rocchio=(prior.rocchio-old.mean(0))@old.T
 z=prior.support(a,paid,new_queries).old_queries()[2]
 posterior=z@prior.X.T
 scores=np.stack([Z(b),Z(Z(b)+Z(rocchio)),Z(Z(b)+Z(posterior))])
 ix=np.argsort(-scores,axis=2,kind='stable')[:,:,:100]
 values=np.take_along_axis(scores,ix[:,:,:TOP],axis=2)
 qid,did=[],[]
 index=np.empty((len(POLICIES),len(queries),TOP),dtype=np.int32)
 for j in range(len(queries)):
  owns={}
  for k in range(len(POLICIES)):
   for i,doc in enumerate(ix[k,j,:TOP]):
    if doc not in owns:
     owns[doc]=len(qid);qid.append(j);did.append(int(doc))
    index[k,j,i]=owns[doc]
 return dict(qid=np.asarray(qid,dtype='i2'),did=np.asarray(did,dtype='i2'),map=index,
             top100=ix.astype('i2'),stage=values,anchors=a.astype('i2'))

def pieces(text):
 return [match.group().casefold() for match in re.finditer(r'\w+',text)]
def word_map(tok,text):
 encoding=tok.encode(text,add_special_tokens=False)
 ids=np.array(encoding.ids,dtype='i4')
 where=defaultdict(list)
 if len(ids):
  offsets=np.array(encoding.offsets)
  spans=[(m.start(),m.end(),m.group().casefold()) for m in re.finditer(r'\w+',text)]
  if spans:
   begin,end,terms=zip(*spans)
   starts=np.searchsorted(offsets[:,1],begin,side='right')
   stops=np.searchsorted(offsets[:,0],end,side='left')
   for w,i,j in zip(terms,starts.tolist(),stops.tolist()):
    if i<j:where[w].append((i,j))
 return ids,where
def eligible(n,width,used):
 if not n or not width:return 0,np.empty(0,dtype=int)
 if not used:
  w=min(n,width);return w,np.arange(n-w+1)
 start,end=used[0]
 w=min(width,max(start,n-end))
 if w<=0:return w,np.empty(0,dtype=int)
 left=np.arange(max(0,start-w+1))
 right=np.arange(end,n-w+1)
 return w,np.r_[left,right]
def choose(n,width,used,points,weights,rng=None):
 w,starts=eligible(n,width,used)
 if not len(starts):return None
 if rng is not None:i=int(starts[int(rng.integers(len(starts)))])
 else:
  value=np.zeros(len(starts),dtype='d')
  for term,indices in points.items():
   match=np.zeros(len(starts),dtype=bool)
   for p in indices:match|=(starts<=p)&(p<starts+w)
   value+=weights[term]*match
  i=int(starts[np.argmax(value)])
 return i,i+w
class Packing:
 def __init__(self,key,tok,texts,titles,queries):
  self.key=key;self.tok=tok;self.texts=texts;self.titles=titles;self.queries=queries
  self.tok.no_padding();self.tok.no_truncation()
  self.cls=self.tok.token_to_id('<s>' if key=='e5' else '[CLS]')
  self.sep=self.tok.token_to_id('</s>' if key=='e5' else '[SEP]')
  self.pad=self.tok.token_to_id('<pad>' if key=='e5' else '[PAD]')
  self.dot=self.tok.token_to_id('.')
  self.preamble=[self.cls]+(self.tok.encode('passage:',add_special_tokens=False).ids if key=='e5' else [])
  assert None not in [self.cls,self.sep,self.pad,self.dot]
  df=Counter()
  for s in texts:df.update(set(pieces(s)))
  self.df=df
  self.load=functools.lru_cache(maxsize=256)(self._load)
 def _load(self,i):
  title=self.titles[i]
  assert self.texts[i].startswith(title)
  body=self.texts[i][len(title):].strip()
  return word_map(self.tok,title),word_map(self.tok,body)
 def pack(self,qi,di,kind):
  assert kind in VARIANTS
  (head,hw),(body,bw)=self.load(di)
  query=sorted(set(pieces(self.queries[qi])))
  base={word:max(0.,math.log((len(self.texts)+1)/(self.df[word]+.5))-1.) for word in query}
  title=head[:12];m=len(title)
  weights=base.copy()
  hits=0.
  for word in query:
   if any(i<m for i,j in hw.get(word,())):
    hits+=weights[word];weights[word]*=.5
  pos={word:[i for i,j in bw.get(word,())] for word in query if word in bw and weights[word]>0}
  sections=1 if kind=='one' else 2
  room=64-len(self.preamble)-1-m-((1 if m else 0)+sections-1)
  widths=[room] if sections==1 else [(room+1)//2,room//2]
  rng=np.random.default_rng(77701+int(di)) if kind=='random' else None
  ranges=[]
  for width in widths:
   selection=choose(len(body),width,ranges,pos,weights,rng)
   if selection is None:continue
   a,b=selection
   for word,p in pos.items():
    if any(a<=i<b for i in p):
     hits+=weights[word];weights[word]*=.5
   ranges.append(selection)
  ranges.sort()
  if len(ranges)>1:assert ranges[0][1]<=ranges[1][0]
  segments=[]
  def add(ids,locations,a,b):
   if kind=='masked':
    keep=np.ones(b-a,dtype=bool)
    for word in query:
     for start,end in locations.get(word,()):
      if start<b and end>a:keep[max(0,start-a):min(b-a,end-a)]=False
    ids=ids[a:b][keep]
   else:ids=ids[a:b]
   if len(ids):segments.append(ids.tolist())
  add(title,hw,0,m)
  for a,b in ranges:add(body,bw,a,b)
  ids=self.preamble.copy()
  for k,segment in enumerate(segments):
   if k:ids.append(self.dot)
   ids.extend(segment)
  ids.append(self.sep)
  loc=np.full((2,2),-1,dtype='i4')
  if ranges:loc[:len(ranges)]=ranges
  assert len(ids)<=64
  return ids,loc,hits
 def prepare(self,mapdata,kind):
  n=len(mapdata['qid'])
  layout=np.full((n,64),self.pad,dtype='i4')
  lengths=np.empty(n,dtype='i2')
  pos=np.empty((n,2,2),dtype='i4')
  coverage=np.empty(n,dtype='f')
  for i,(q,d) in enumerate(zip(mapdata['qid'],mapdata['did'])):
   seq,loc,match=self.pack(int(q),int(d),kind)
   layout[i,:len(seq)]=seq
   lengths[i]=len(seq);pos[i]=loc;coverage[i]=match
  digest=hashlib.sha256(layout.tobytes()+lengths.tobytes()).hexdigest()
  return layout,dict(lengths=lengths,loc=pos,coverage=coverage,digest=digest)
