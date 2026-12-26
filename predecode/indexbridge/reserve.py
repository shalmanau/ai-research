"""Frozen partitions and scoring for the additional questions."""
from pathlib import Path
import numpy as np
from dataset import fetch_data,qrels,canon,read_text,combined,digest_ids
from download import fetch,DS
from judge import Judgments
from zero import Text,timed
import json,time
ROOT=Path('reserve')
DEV='b1d38b5e8f78c4a5820bce2b7ec2db54911d7690dc601e76811846b211180bd8'
TASKS=('scifact','nfcorpus')
CHUNK=128
def split(task):
 folder=Path('corpus')
 base=fetch_data(folder,task)
 qt=read_text(folder/(task+'_queries.parquet'))
 tr=qrels(folder/(task+'_train.tsv'))
 todo=[]
 if task=='nfcorpus':
  path=folder/'nfcorpus_dev.tsv'
  src='https://huggingface.co/datasets/BeIR/nfcorpus-qrels/resolve/'+DS[task][1]+'/dev.tsv'
  fetch(src,path,DEV)
  todo.append(('dev',qrels(path)))
 todo.append(('train',tr))
 seen=set(base['query_ids']);text=set(map(canon,base['queries']))
 titles={k:canon(v) for k,v in zip(base['doc_ids'],base['titles'])}
 doc={k:canon(v) for k,v in zip(base['doc_ids'],base['docs'])}
 numeric={k:i for i,k in enumerate(base['doc_ids'])}
 used={doc[k] for r in base['qrels'] for k in r}
 names=[];questions=[];gold=[];strata=[];unseen=[];copies=[];cluster=[]
 discarded={}
 for tag,labels in todo:
  n=len(names)
  for key,fields in qt.items():
   if key not in labels or key in seen:continue
   query=combined(fields);normalized=canon(query)
   if not normalized or normalized in text:continue
   assert key in qt and set(labels[key])<=set(doc)
   names.append(key);questions.append(query);gold.append(labels[key]);strata.append(tag)
   repeats=any(doc[d] in used for d in labels[key])
   iscopy=any(normalized in (doc[d],titles[d]) for d in labels[key])
   unseen.append(not repeats);copies.append(iscopy)
   # First maximum follows qrel file order, independent of the corpus ordering.
   winner=max(labels[key],key=labels[key].get)
   cluster.append(numeric[winner])
   seen.add(key);text.add(normalized)
  discarded[tag]=len(labels)+n-len(names)
 assert len(set(names))==len(names)==len(set(map(canon,questions)))
 assert not set(names).intersection(base['query_ids'])
 assert not set(map(canon,questions)).intersection(map(canon,base['queries']))
 meta=dict(task=task,n=len(names),discarded=discarded,query_hash=digest_ids(names),doc_hash=digest_ids(base['doc_ids']))
 batch=dict(ids=np.array(names),cluster=np.array(cluster),strata=np.array(strata),
            unseen=np.array(unseen),copy=np.array(copies))
 return base,questions,gold,meta,batch

class Evaluation:
 def __init__(self,ids,gold,batch,meta):
  self.j=Judgments(ids,gold)
  self.n=len(gold);self.m=len(ids);self.batch=batch;self.meta=meta
  self.tops={};self.scores={};self.complete={}
 def add(self,key,s,start=0):
  if key not in self.scores:
   self.tops[key]=np.zeros((self.n,10),dtype='u2')
   self.scores[key]=np.zeros((3,self.n),dtype='f')
   self.complete[key]=np.zeros(self.n,dtype=bool)
  assert s.shape[1]==self.m and s.shape[0]<=self.n-start
  for i in range(0,len(s),CHUNK):
   last=min(i+CHUNK,len(s))
   rows=slice(start+i,start+last)
   assert not self.complete[key][rows].any()
   ids=self.j.top(s[i:last],100)
   v=self.j.G[rows][np.arange(len(ids))[:,None],ids]
   result=np.stack(((v[:,:10]@self.j.dc)/self.j.ideal[rows],(v>0).sum(1)/self.j.total[rows],
                    np.max((v[:,:10]>0)/np.arange(1,11),axis=1)))
   self.tops[key][rows]=ids[:,:10]
   self.scores[key][:,rows]=result
   self.complete[key][rows]=True
 def write(self,path):
  assert len(self.tops)>0 and all(x.all() for x in self.complete.values())
  names=list(self.tops)
  obj=dict(names=names,tops=np.array([self.tops[k] for k in names]),scores=np.array([self.scores[k] for k in names]),
           meta=json.dumps(self.meta,sort_keys=True),**self.batch)
  staging=path.with_suffix('.partial.npz')
  np.savez_compressed(staging,**obj)
  staging.replace(path)

if __name__=='__main__':
 for task in TASKS:
  base,questions,gold,meta,data=split(task)
  print(task,meta)
  for strata in ('train','dev'):
   mask=data['strata']==strata
   print(strata,mask.sum(),data['unseen'][mask].sum(),data['copy'][mask].sum(),len(set(data['cluster'][mask])))
