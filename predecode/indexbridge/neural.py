"""Small-anchor comparisons using published transfer losses and frozen encoders."""
from pathlib import Path
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
import time,os,gc,sys,resource
from experiment import Trial,ROOT,VIEWS
from judge import Judgments,load_corpus
from bridge import bm25,select,mixture_tmc
t.set_num_threads(1);t.set_num_interop_threads(1)
class SwiGLU(nn.Module):
 def __init__(self,width=4096):
  super().__init__()
  self.w=nn.Linear(384,2*width,bias=False)
  self.v=nn.Linear(width,384,bias=False)
 def forward(self,x):
  a,b=self.w(x).chunk(2,dim=-1)
  return F.normalize(self.v(F.silu(a)*b),dim=-1)
def mlp():
 return nn.Sequential(nn.Linear(384,1920),nn.SELU(),nn.Linear(1920,1920),nn.SELU(),
                      nn.Linear(1920,1920),nn.SELU(),nn.Linear(1920,384))
def mal(pred,dst):
 diag=(1.-(pred*dst).sum(-1)).mean()
 g=pred@pred.T
 collapse=(g.square().sum()-g.diagonal().square().sum())/(len(g)*(len(g)-1))
 return diag+collapse
def fuzzy(pred,dst):
 similarity=pred@dst.T
 error=t.relu(similarity-dst@dst.T)
 # Positive diagonal replaces, rather than adds to, the corresponding pair margin.
 return (error.square().sum()-error.diagonal().square().sum()+(1.-similarity.diagonal()).square().sum())/len(dst)**2
def train(source,target,queries,model,seed):
 t.manual_seed(seed)
 x=t.from_numpy(source);y=t.from_numpy(target)
 if model=='era':
  net=SwiGLU();epochs,bs,lr=20,128,1.e-4;criterion=mal
 elif model=='hv':
  net=mlp();epochs,bs,lr=40,1792,.001;criterion=fuzzy
 else:raise ValueError(model)
 optimizer=t.optim.Adam(net.parameters(),lr=lr)
 records=[]
 for epoch in range(epochs):
  acc=0.
  for ids in t.randperm(len(x)).tensor_split(int(np.ceil(len(x)/bs))):
   optimizer.zero_grad(set_to_none=True)
   pred=F.normalize(net(x[ids]),dim=-1)
   loss=criterion(pred,y[ids])
   acc+=float(loss.detach())*len(ids)
   loss.backward()
   optimizer.step()
  records.append(acc/len(x))
  if epoch in (0,4,epochs-1):print(model,'epoch',epoch+1,'loss %.7f'%records[-1],'CPU',round(time.process_time(),2),flush=True)
 with t.no_grad():
  mapped=F.normalize(net(t.from_numpy(queries)),dim=-1).numpy()
  training=float((F.normalize(net(x),dim=-1)*y).sum(-1).mean())
 assert np.isfinite(records).all() and np.isfinite(mapped).all()
 return mapped,training,np.array(records)
def run(limit,task,model,seed,old_names):
 data,bank=load_corpus(task,limit)
 b=bm25(data['docs'],data['queries'])
 judge=Judgments(data['doc_ids'],data['qrels'])
 path=ROOT/f'n{limit}';path.mkdir(parents=True,exist_ok=True)
 view={444091:'u10a',444092:'u10b',444093:'u10c'}[seed]
 for old in old_names:
  new='mini' if old=='e5' else 'e5'
  base=task+'_'+old
  name=model+'_'+view
  if (path/(base+'_'+name+'.npz')).exists():continue
  start=time.process_time()
  prior=bank[old]['docs']
  a=select(prior,*VIEWS[view])
  q=bank[new]['queries']
  x=bank[new]['docs'][a]
  mapper,cosine,loss=train(x,prior[a],q,model,seed)
  scores=mapper@prior.T
  trial=Trial(path,base,judge,name,b)
  trial.extra.update(seed=seed,anchors=a.astype('u2'),training_cosine=cosine,loss=loss)
  trial.add_combo(model,scores,weights=True)
  trial.add_combo('tmc_'+model,mixture_tmc(scores,q@x.T,a),full=False)
  trial.save()
  print(task,view,old,'elapsed',round(time.process_time()-start,2),flush=True)
  gc.collect()
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('--limit',type=int,default=64)
 p.add_argument('--tasks',nargs='+',default=['scifact','nfcorpus'])
 p.add_argument('--models',nargs='+',default=['era'])
 p.add_argument('--seeds',type=int,nargs='+',default=[444091])
 p.add_argument('--old',nargs='+',default=['mini','e5'])
 args=p.parse_args()
 for model in args.models:
  for seed in args.seeds:
   for task in args.tasks:run(args.limit,task,model,seed,args.old)
