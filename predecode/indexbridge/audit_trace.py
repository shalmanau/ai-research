"""Recompute token features independently from the Hugging Face model, using per-pair FP64 math."""
import torch as t
import numpy as np
from pathlib import Path
from transformers import AutoModel,AutoTokenizer
from span_inputs import Packing
from span_score import load,ROOT
from judge import load_corpus
from summary import save
import time,gc
t.set_num_threads(1);t.set_num_interop_threads(1)
def normalize(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-8)
def local(x):return normalize(x-x.mean(0))
def score(a,b,aq,bd,i,j,dot):
 u=np.arange(len(aq));v=np.arange(len(bd))
 qi=(u>=i)&(u+1<len(aq))&(aq!=dot)
 di=(v>=j)&(v+1<len(bd))&(bd!=dot)
 identical=aq[qi,None]==bd[None,di]
 def maximum(q,d,reverse=False,exclude=False):
  z=q[qi]@d[di].T
  if reverse:z=z.T
  if not z.size:return 0.
  if not exclude:return z.max(1).mean()
  return np.mean([r[~m].max() if (~m).any() else 0. for r,m in zip(z,identical)])
 half=len(a)//2
 ca=local(a[half]);cb=local(b[half]);ea=local(a[-1]);eb=local(b[-1])
 fa=normalize(a[-1]);fb=normalize(b[-1]);raw=maximum(fa,fb);rev=maximum(fa,fb,True)
 za=normalize(ea-ca);zb=normalize(eb-cb)
 return dict(raw0=maximum(normalize(a[0]),normalize(b[0])),
             raw_mid=maximum(normalize(a[half]),normalize(b[half])),raw_end=raw,
             sym_end=(2*raw*rev/(raw+rev) if raw+rev>1.e-7 else 0.),
             mid=maximum(ca,cb),end=maximum(ea,eb),delta=maximum(za,zb),
             last=maximum(normalize(ea-local(a[-2])),normalize(eb-local(b[-2]))),
             offdiag=maximum(za,zb,exclude=True),exact=(identical.any(1).mean() if len(identical) else 0.))
@t.inference_mode()
def run():
 rows=[]
 for key,name in [('mini','all-MiniLM-L6-v2'),('e5','multilingual-e5-small')]:
  folder=Path('../cache')/name
  tokenizer=AutoTokenizer.from_pretrained(folder,use_fast=True,local_files_only=True)
  model=AutoModel.from_pretrained(folder,local_files_only=True,attn_implementation='eager').eval()
  for task in ('scifact','nfcorpus'):
   base=task+'_'+key
   if not (ROOT/f'{base}_trace.npz').exists():continue
   data,bank=load_corpus(task,64)
   candidates=load(ROOT/f'{base}_candidates.npz');ref=load(ROOT/f'{base}_trace.npz')
   doc_tokenizer=AutoTokenizer.from_pretrained(folder,use_fast=True,local_files_only=True)
   packer=Packing(key,doc_tokenizer.backend_tokenizer,data['docs'],data['titles'],data['queries'])
   pack_reference=load(ROOT/f'{base}_pack.npz')
   assert pack_reference['digest']==ref['digest']
   shared=Packing(key,tokenizer.backend_tokenizer,data['docs'],data['titles'],data['queries'])
   changes=0
   qpre='query: ' if key=='e5' else ''
   qlen=1+len(tokenizer.encode(qpre.strip(),add_special_tokens=False))
   qrows=np.random.default_rng(832321).permutation(len(candidates['qid']))[:12]
   tokens=[];documents=[]
   for ix in qrows:
    i=int(candidates['qid'][ix]);j=int(candidates['did'][ix])
    text=qpre+data['queries'][i]
    tokens.append(tokenizer(text,truncation=True,max_length=64)['input_ids'])
    dids,where,cov=packer.pack(i,j,'pack')
    assert np.array_equal(where,pack_reference['loc'][ix])
    assert len(dids)==pack_reference['lengths'][ix]
    assert abs(cov-pack_reference['coverage'][ix])<2.e-5
    documents.append(dids)
    bad=shared.pack(i,j,'pack')[0]
    changes+=int(bad!=dids)
   n=len(qrows)
   x=t.tensor([z+[packer.pad]*(64-len(z)) for z in tokens+documents])
   mask=t.arange(64)[None,:]<t.tensor([len(z) for z in tokens+documents])[:,None]
   layers=model(input_ids=x,attention_mask=mask.long(),output_hidden_states=True).hidden_states
   result=[]
   for i in range(n):
    q=np.array(tokens[i]);d=np.array(documents[i])
    a=[layer[i,:len(q)].double().numpy() for layer in layers]
    b=[layer[n+i,:len(d)].double().numpy() for layer in layers]
    s=score(a,b,q,d,qlen,len(packer.preamble),packer.dot)
    result.append([s[name] for name in ref['names']])
   diff=np.max(abs(np.array(result)-ref['features'][qrows]),axis=0)
   assert max(diff)<.00015,diff
   for method,err in zip(ref['names'],diff):rows.append(dict(task=task,key=key,feature=method,pairs=n,max_error=err,changed_when_shared=changes))
   packer.load.cache_clear();shared.load.cache_clear()
   print(task,key,n,'altered if shared',changes,'maximum discrepancy',float(max(diff)),'CPU',round(time.process_time(),2),flush=True)
   del layers,bank,packer
  del model,tokenizer
  gc.collect()
 save(ROOT/'trace_audit.csv',rows)
if __name__=='__main__':run()
