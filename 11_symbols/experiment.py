"""One neural block, a discrete alphabet and three decimal addends."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'

import itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
ROOT=Path(__file__).resolve().parent
SEEDS=range(100,112)
CONDITIONS={'two':2,'three':3,'six':6,'pair':3,'placebo':3}
STEPS=700
TRIPLES=np.array(list(itertools.combinations_with_replacement(range(10),3)))
# A word denotes three unordered digits in a column, never their carry.
KEY=TRIPLES@np.array([100,10,1])
INDEX=np.searchsorted(KEY,np.sort(np.array(list(itertools.product(range(10),repeat=3))),axis=1)@np.array([100,10,1]))
B=len(TRIPLES)
assert B==220
SUM=torch.tensor(TRIPLES.sum(1))

class Block(nn.Module):
    def __init__(self,k,h=48):
        super().__init__()
        self.k=k
        self.x=nn.Embedding(B,h)
        self.s=nn.Embedding(k+1,h)
        self.m=nn.Sequential(nn.Linear(h*2,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,k+10))

    def forward(self):
        # All local inputs fit into a single batch.
        u=self.x.weight[:,None,:].expand(-1,self.k+1,-1)
        v=self.s.weight[None].expand(B,-1,-1)
        z=self.m(torch.cat([u,v],2))
        return z[:,:,:10],z[:,:,10:]

def batch(g):
    x=torch.stack([torch.randperm(B,generator=g) for _ in range(4)])
    x[1,B//2:]=x[1,:B//2].clone()
    # Only the four low decimal digits of the true sum are training targets.
    total=sum(SUM[x[j]]*10**j for j in range(4))
    return x,[(total//10**j)%10 for j in range(4)]

def objective(model,x,y,mode,shuffle):
    digits,messages=model()
    digits=digits.softmax(-1)[x]
    messages=messages.softmax(-1)[x]
    q=torch.zeros(B,model.k+1)
    q[:,-1]=1.
    error=bonus=0.
    for j in range(4):
        # Exact marginal probability of each output digit under a categorical
        # channel. No expectations of embeddings enter the nonlinear network.
        p=digits[j,torch.arange(B),:,y[j]]
        error=error-(p*q).sum(1).clamp(min=1e-10).log().mean()
        q=F.pad(torch.bmm(q[:,None,:],messages[j]).squeeze(1),(0,1))
        if j==0 and mode in ('pair','placebo','mean'):
            qa,qb=q.chunk(2)
            agreement=(qa*qb).sum(1)
            label=(y[1][:B//2]==y[1][B//2:]).float()
            if mode=='placebo':
                label=label[torch.randperm(B//2,generator=shuffle)]
            if mode=='mean':
                label=label.mean()
            bonus=6*(agreement-label).square().mean()
    return error,bonus

def train(seed,mode,steps=STEPS,diagnostic=False):
    torch.manual_seed(seed)
    model=Block(3 if mode=='mean' else CONDITIONS[mode])
    opt=torch.optim.AdamW(model.parameters(),lr=.009)
    data=torch.Generator().manual_seed(seed+600)
    noise=torch.Generator().manual_seed(seed+1100)
    curve=[]
    for step in range(1,steps+1):
        err,bonus=objective(model,*batch(data),mode,noise)
        opt.zero_grad()
        (err+bonus).backward()
        opt.step()
        if step==1 or step%50==0:
            curve.append(dict(seed=seed,mode=mode,step=step,digit_loss=err.item(),pair_loss=float(bonus.detach()) if torch.is_tensor(bonus) else 0.))
    with torch.no_grad():
        y,p=model()
        # A table of hard decisions is an exact executable export of this model.
        table=torch.stack([y.argmax(-1),p.argmax(-1)],-1).numpy().astype(np.uint8)
    if diagnostic:
        p=p.softmax(-1)
        h=-(p*p.clamp(min=1e-12).log2()).sum(2)
        q=p[:,-1,:].mean(0)
        stats={'entropy1':float(h[:,-1].mean()),'entropy2':float((h[:,:-1].mean(0)*q).sum()),
            **{f'fraction_{i}':float(v) for i,v in enumerate(q)}}
        return table,curve,stats
    return table,curve

def run():
    tables={}
    rows=[]
    for seed in SEEDS:
        for mode in CONDITIONS:
            table,curve=train(seed,mode)
            tables[f'{mode}_{seed}']=table
            rows.extend(curve)
        np.savez_compressed(ROOT/'machines.npz',**tables)
        pd.DataFrame(rows).to_csv(ROOT/'learning.csv',index=False)
        print(f'Готово моделей: {len(tables)} из {len(SEEDS)*len(CONDITIONS)}',flush=True)
    return tables

if __name__=='__main__':
    run()
