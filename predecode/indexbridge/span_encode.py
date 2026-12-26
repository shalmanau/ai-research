"""Offline simulation of query-directed passage purchases. Save scalars, lengths and offsets."""
import time,os
START=time.process_time()
from pathlib import Path
import numpy as np
from span_inputs import documents,Packing,VARIANTS
from bridge import select
from judge import load_corpus
from embedding import models_or_fail
from speed import LM,t
import argparse,sys,gc
ROOT=Path('spans')
def save(p,**fields):
 temp=p.with_name(p.stem+'.staging.npz')
 np.savez_compressed(temp,**fields);temp.replace(p)
def load(p):
 with np.load(p,allow_pickle=False) as z:return dict(z)
def plan(task,key,data,bank):
 p=ROOT/f'{task}_{key}_candidates.npz'
 if p.exists():return load(p)
 old='mini' if key=='e5' else 'e5'
 X=bank[old]['docs']
 anchor=select(X,2,444091)
 a=documents(data['docs'],data['queries'],X,bank[key]['queries'],bank[key]['docs'][anchor])
 assert np.array_equal(a['anchors'],anchor)
 ref=bank[key]['queries'][a['qid']]
 target=bank[key]['docs'][a['did']]
 a['head64']=(ref*target).sum(1)
 a['length64']=bank[key]['used'][a['did']]
 save(p,**a)
 print(task,key,'queries',len(data['queries']),'unique pairs',len(a['qid']),'CPU',round(time.process_time()-START,2),flush=True)
 return a
@t.inference_mode()
def measure(lm,task,mode,packer,candidates,queries):
 path=ROOT/f'{task}_{lm.key}_{mode}.npz'
 if path.exists():return
 start=time.process_time()
 ids,details=packer.prepare(candidates,mode)
 lengths=details['lengths'];n=len(lengths)
 idx=np.argsort(lengths,kind='stable')
 cache=path.with_name(path.stem+'.checkpoint.npz')
 if cache.exists():
  part=load(cache)
  assert str(part['digest'])==details['digest']
  scores=part['scores'];begin=int(part['offset'])
 else:
  scores=np.full(n,np.nan,dtype='f');begin=0
 print(task,lm.key,mode,n,'pairs',int(lengths.sum()),'tokens','CPU',round(time.process_time()-START,2),flush=True)
 for j in range(begin,n,32):
  rows=idx[j:j+32]
  k=int(lengths[rows].max())
  source=np.ascontiguousarray(ids[rows,:k],dtype='i8')
  mask=np.arange(k)[None,:]<lengths[rows,None]
  vec=lm.forward(t.from_numpy(source),t.from_numpy(mask)).numpy()
  q=queries[candidates['qid'][rows]]
  scores[rows]=np.sum(vec*q,axis=1)
  end=j+len(rows)
  if end%512==0 or end==n:
   save(cache,scores=scores,offset=end,digest=details['digest'])
   print(task,lm.key,mode,end,'of',n,'stage',round(time.process_time()-start,1),'CPU',round(time.process_time()-START,1),flush=True)
 assert np.isfinite(scores).all() and abs(scores).max()<=1.00001
 save(path,**details,scores=scores,cpu=time.process_time()-start,task=task,key=lm.key,mode=mode)
def run(tasks,models,kinds):
 ROOT.mkdir(exist_ok=True)
 for key in models:
  models_or_fail(Path('../cache'),key,False)
  lm=LM(key)
  for task in tasks:
   todo=[kind for kind in kinds if not (ROOT/f'{task}_{key}_{kind}.npz').exists()]
   if not todo:continue
   data,bank=load_corpus(task,64)
   candidates=plan(task,key,data,bank)
   packer=Packing(key,lm.tok,data['docs'],data['titles'],data['queries'])
   for kind in todo:
    measure(lm,task,kind,packer,candidates,bank[key]['queries'])
   packer.load.cache_clear()
   del packer,bank,data,candidates
   gc.collect()
  del lm
  gc.collect()
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--tasks',nargs='+',default=['scifact','nfcorpus'])
 p.add_argument('--models',nargs='+',default=['mini','e5'])
 p.add_argument('--modes',nargs='+',choices=VARIANTS,default=VARIANTS)
 args=p.parse_args()
 run(args.tasks,args.models,args.modes)
