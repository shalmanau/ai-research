"""Linear-gain nDCG@10, Recall@100, MRR@10. Test split is always separate from tuning."""
import numpy as np
from pathlib import Path
import json
from dataset import fetch_data,digest_ids
PART=96
class Judgments:
 def __init__(self,docs,qrels):
  where={doc:j for j,doc in enumerate(docs)}
  G=np.zeros((len(qrels),len(docs)),dtype='f')
  self.ideal=np.empty(len(qrels),dtype='d')
  self.dc=1./np.log2(2+np.arange(10))
  for i,r in enumerate(qrels):
   for j,v in r.items():G[i,where[j]]=v
   vals=sorted(r.values(),reverse=True)[:10]
   self.ideal[i]=self.dc[:len(vals)]@vals
  self.total=np.count_nonzero(G>0,axis=1)
  assert self.total.min()>0 and self.ideal.min()>0
  self.G=G
 def top(self,s,k):
  assert np.isfinite(s).all() and s.shape[1]==self.G.shape[1] and s.shape[1]>k
  # The sorted prefix is identical to stable descending sort, including ties at the cut.
  idx=np.argpartition(-s,kth=k,axis=1)[:,:k+1]
  j=np.arange(len(s))[:,None]
  vals=s[j,idx]
  order=np.lexsort((idx,-vals),axis=1)
  cut=idx[j,order[:,:k]]
  ties=vals[j,order[:,k:k+1]]==vals[j,order[:,k-1:k]]
  if ties.any():
   rows=ties.ravel()
   cut[rows]=np.argsort(-s[rows],axis=1,kind='stable')[:,:k]
  return cut
 def training(self,s):
  assert s.shape[0]==PART
  order=self.top(s,10)
  return float(((self.G[np.arange(PART)[:,None],order]@self.dc)/self.ideal[:PART]).mean())
 def test(self,s):
  assert s.shape==self.G.shape
  order=self.top(s[PART:],100)
  vals=self.G[PART:][np.arange(len(order))[:,None],order]
  ndcg=(vals[:,:10]@self.dc)/self.ideal[PART:]
  recall=(vals>0).sum(axis=1)/self.total[PART:]
  rr=np.max((vals[:,:10]>0)/(1+np.arange(10)),axis=1)
  return np.stack((ndcg,recall,rr)),order[:,:10]
def load_corpus(name,limit):
 files=Path('corpus');cache=Path('local' if limit==64 else '../data/index256')
 from download import get_corpus
 get_corpus(files,name,json.loads((files/'hashes.json').read_text()))
 data=fetch_data(files,name)
 bank={}
 for k in ('mini','e5'):
  with np.load(cache/f'{name}_{k}_{limit}.npz',allow_pickle=False) as z:
   meta=json.loads(str(z['meta']))
   assert meta['max_len']==limit and meta['key']==k and meta['dataset']==name
   assert meta['doc_hash']==digest_ids(data['doc_ids']) and meta['query_hash']==digest_ids(data['query_ids'])
   assert meta['audit']==data['audit'] and meta['model'][0].endswith('all-MiniLM-L6-v2' if k=='mini' else 'multilingual-e5-small')
   n=len(data['docs'])
   for f in ('docs','queries'):
    assert z[f].shape==(len(data[f]),384) and z[f].dtype==np.float32
    assert np.max(abs(np.linalg.norm(z[f],axis=1)-1))<2.e-5
   assert np.array_equal(z['used'],np.minimum(z['lengths'],limit))
   assert len(z['lengths'])==len(data['queries'])+n
   bank[k]={a:z[a] for a in ('docs','queries','lengths','used')}
   bank[k]['meta']=meta
 return data,bank
