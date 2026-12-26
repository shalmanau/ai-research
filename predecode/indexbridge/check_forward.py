"""Independent check against stock Hugging Face model, tokenizer, and attention code."""
import os,time
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer
from judge import load_corpus
import sys,json,gc
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
@torch.inference_mode()
def run(tasks,limits):
 for key,name in [('mini','all-MiniLM-L6-v2'),('e5','multilingual-e5-small')]:
  folder=Path('../cache')/name
  tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True,use_fast=True)
  encoder=AutoModel.from_pretrained(folder,local_files_only=True,attn_implementation='eager').eval()
  for limit in limits:
   for task in tasks:
    z=Path('local' if limit==64 else '../data/index256')/f'{task}_{key}_{limit}.npz'
    if not z.exists():continue
    data,bank=load_corpus(task,limit)
    c=bank[key];n=len(c['docs'])
    # Stratify by source length and keep distinct held-out test queries.
    ix=np.argsort(c['lengths'][:n],kind='stable')[np.linspace(0,n-1,6,dtype=int)]
    iy=np.linspace(96,len(c['queries'])-1,6,dtype=int)
    raw=[('passage: ' if key=='e5' else '')+data['docs'][i] for i in ix]
    raw.extend([('query: ' if key=='e5' else '')+data['queries'][j] for j in iy])
    target=np.concatenate([c['docs'][ix],c['queries'][iy]])
    batch=tokenizer(raw,padding=True,max_length=limit,truncation=True,return_tensors='pt')
    weights=batch.attention_mask.float().unsqueeze(2)
    assert np.array_equal(weights.sum(1).ravel().numpy(),c['used'][np.r_[ix,n+iy]])
    rep=encoder(**batch).last_hidden_state
    pred=F.normalize((rep*weights).sum(1)/weights.sum(1),dim=1).numpy()
    change=np.abs(pred-target)
    diff=np.linalg.norm(pred-target,axis=-1)
    print(key,limit,task,'n',len(target),'maxabs',change.max(),'max L2',diff.max(),'CPU',time.process_time(),flush=True)
    assert diff.max()<.0001 and change.max()<.00005
  del encoder,tokenizer
  gc.collect()
if __name__=='__main__':run(['scifact','nfcorpus'],[64,256])
