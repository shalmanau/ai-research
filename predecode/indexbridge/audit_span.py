"""Reproduce rankings and selected encoder scores with stock Transformers attention."""
from pathlib import Path
import numpy as np
from span_inputs import Packing,POLICIES,VARIANTS
from span_score import load,ROOT
from judge import PART,load_corpus
from collections import Counter
import csv,time,gc,sys,os
from summary import save
def check_ranks(task,key,data):
 p=ROOT/f'{task}_{key}_ranking'
 g=load(p.with_suffix('.npz'))
 with p.with_suffix('.csv').open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==len(g['names'])==len(set(g['names']))
 wh={d:j for j,d in enumerate(data['doc_ids'])}
 y=np.zeros((len(data['queries']),len(data['docs'])),dtype='i2')
 ideal=[]
 for i,ans in enumerate(data['qrels']):
  for doc_id,val in ans.items():y[i,wh[doc_id]]=val
  ideal.append(sum(v/np.log2(2+j) for j,v in enumerate(sorted(ans.values(),reverse=True)[:10])))
 ideal=np.asarray(ideal)
 s=load(ROOT/f'{task}_{key}_candidates.npz')
 for j,r in enumerate(rows):
  m=r['feature'];policy=r['policy'];k=int(r['k']);pidx=POLICIES.index(policy)
  assert g['names'][j]==f"{policy}/{k}/{m}/{r['version']}"
  ids=g['top10'][j]
  initial=s['top100'][pidx,PART:]
  assert np.array_equal(ids[:,k:],initial[:,k:10])
  assert np.array_equal(np.sort(ids[:,:k]),np.sort(initial[:,:k]))
  metric=g['metrics'][j]
  grades=y[PART:][np.arange(len(ids))[:,None],ids]
  assert np.allclose((grades/np.log2(2+np.arange(10))).sum(1)/ideal[PART:],metric[0],rtol=0,atol=2.e-6)
  assert np.allclose(((grades>0)/np.arange(1,11)).max(1),metric[2],rtol=0,atol=2.e-6)
  recall=np.count_nonzero(y[PART:][np.arange(len(ids))[:,None],initial],axis=1)/np.count_nonzero(y[PART:],axis=1)
  assert np.allclose(recall,metric[1],rtol=0,atol=2.e-6)
  assert abs(float(r['ndcg'])-metric[0].mean())<1.e-6
  assert int(r['total_tokens'])==int(r['support_tokens'])+int(r['test_tokens'])+int(r['tune_tokens'])
  if m not in VARIANTS:continue
  arrays=load(ROOT/f'{task}_{key}_{m}.npz')
  slots=s['map'][pidx,:,:k]
  lens=arrays['lengths'][slots]
  assert int(r['test_tokens'])==int(lens[PART:].sum())*int(float(r['weight'])>0)
  assert int(r['tune_tokens'])==int(lens[:PART].sum())*int(r['version']=='tuned')
  vals=arrays['scores'][slots]
  target=s['top100'][pidx,:,:k]
  h=s['stage'][pidx,:,:k]
  mu=vals.mean(axis=1,keepdims=True)
  scale=np.sqrt(np.mean((vals-mu)**2,axis=1,keepdims=True))
  norm=(vals-mu)/np.maximum(scale,1.e-7)
  combined=h+float(r['weight'])*norm
  rank=np.argsort(-combined,axis=1,kind='stable')
  assert np.array_equal(np.take_along_axis(target,rank,axis=1)[PART:],ids[:,:k])
  if r['version']=='tuned':
   weights=(0.,.25,.5,.75,1.,1.5,2.,4.,8.)
   test=[]
   for w in weights:
    sorted_ids=np.argsort(-(h[:PART]+w*norm[:PART]),axis=1,kind='stable')
    head=np.take_along_axis(target[:PART],sorted_ids,axis=1)
    whole=np.concatenate([head,s['top100'][pidx,:PART,k:10]],axis=1)
    grade=y[np.arange(PART)[:,None],whole]
    test.append(float(((grade/np.log2(2+np.arange(10))).sum(1)/ideal[:PART]).mean()))
   assert abs(max(test)-float(r['validation']))<1.e-6
   assert abs(max(test)-test[weights.index(float(r['weight']))])<1.e-6
 return len(rows)*len(ids)
def run(check_hf=True):
 if check_hf:
  import torch
  from transformers import AutoModel,AutoTokenizer
  torch.set_num_threads(1);torch.set_num_interop_threads(1)
 rows=[]
 for key,name in [('mini','all-MiniLM-L6-v2'),('e5','multilingual-e5-small')]:
  if check_hf:
   folder=Path('../cache')/name
   tok=AutoTokenizer.from_pretrained(folder,use_fast=True,local_files_only=True)
   model=AutoModel.from_pretrained(folder,local_files_only=True,attn_implementation='eager').eval()
  for task in ('scifact','nfcorpus'):
   if not (ROOT/f'{task}_{key}_ranking.npz').exists():continue
   data,bank=load_corpus(task,64)
   total=check_ranks(task,key,data)
   print('rank audit',task,key,total,round(time.process_time(),2),flush=True)
   if not check_hf:continue
   layout=load(ROOT/f'{task}_{key}_candidates.npz')
   packer=Packing(key,tok.backend_tokenizer,data['docs'],data['titles'],data['queries'])
   selected=np.random.default_rng(216353).permutation(len(layout['qid']))[:18]
   for m in VARIANTS:
    path=ROOT/f'{task}_{key}_{m}.npz'
    if not path.exists():continue
    scores=load(path)
    x=[];l=[]
    for i in selected:
     ids,where,match=packer.pack(int(layout['qid'][i]),int(layout['did'][i]),m)
     assert np.array_equal(where,scores['loc'][i])
     if where[1,0]>=0:assert where[0,1]<=where[1,0]
     assert len(ids)==scores['lengths'][i] and len(ids)<=64
     assert abs(match-scores['coverage'][i])<2.e-5
     x.append(ids+[packer.pad]*(64-len(ids)));l.append(len(ids))
    batch=torch.tensor(x);mask=torch.arange(64)[None,:]<torch.tensor(l)[:,None]
    with torch.inference_mode():
     z=model(input_ids=batch,attention_mask=mask.long()).last_hidden_state
     z=torch.nn.functional.normalize((z*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True),dim=-1)
    pred=np.einsum('ij,ij->i',z.numpy(),bank[key]['queries'][layout['qid'][selected]])
    err=float(max(abs(pred-scores['scores'][selected])))
    assert err<.00005
    print(task,key,m,'verified encoder',len(selected),'max error',err,flush=True)
    rows.append(dict(task=task,key=key,variant=m,pairs=len(selected),max_error=err,ranking_rows=total))
   packer.load.cache_clear()
   del packer
  if check_hf:
   del model,tok
   gc.collect()
 if check_hf:save(ROOT/'audit.csv',rows)
if __name__=='__main__':run('--ranks' not in sys.argv)
