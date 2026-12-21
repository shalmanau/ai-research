"""A single recurrent query attends to two immutable, randomly shuffled tables."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
import torch as t
from torch import nn
import time,sys
ROOT=Path(__file__).resolve().parent
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
N,D,T=8,48,5
SEEDS=range(40,56)
MODES=('cold','base','noise','swap')
def rng(seed):
    return t.Generator().manual_seed(seed)
def sample(n,gen):
    return t.randint(N,(n,),generator=gen),t.rand(n,2,N,generator=gen).argsort(-1)
def take(m,s):
    return m.gather(1,s[:,None]).flatten()
def ans(s,m):
    return take(m[:,1],take(m[:,0],s))
def slots(m):
    return (m+t.arange(2)[None,:,None]*N).flatten(1)
def perturb(x,y,g):
    v=t.randn(x.shape,generator=g)
    return x+nn.functional.normalize(v,dim=1)*(x-y).norm(dim=1,keepdim=True)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.start=nn.Embedding(N,D)
        self.key=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*N))
        self.val=nn.Parameter(t.randn(2,N,D)*.6)
        self.ff=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.read=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,N))
    def step(self,h,m):
        # Equivalent to cross-attention on 16 fixed learned addresses.
        att=self.key(h).softmax(1)
        a=t.zeros_like(att).scatter(1,m,att)
        z=h+a@self.val.flatten(0,1)
        return z+self.ff(z)
    def traj(self,s,m,corrupt=None,cut=None,g=None):
        h=self.start(s)
        states=[h]
        mm=slots(m)
        for k in range(1,T+1):
            h=self.step(h,mm)
            if cut==k:
                x,y=h[:64],h[64:128].detach()
                alt=y if corrupt=='swap' else perturb(x,y,g).detach()+x-x.detach()
                h=t.cat((alt,h[64:]))
            states.append(h)
        return states
    def finish(self,h,m,k):
        mm=slots(m)
        for _ in range(k,T):
            h=self.step(h,mm)
        return self.read(h).argmax(1)

def train(seed,mode):
    t.manual_seed(seed)
    net=Model()
    optim=t.optim.AdamW(net.parameters(),lr=.004)
    gen,extra=rng(6000+seed),rng(9000+seed)
    history=[]
    for i in range(1100):
        s,m=sample(256,gen)
        s[:64]=s[64:128]
        if mode!='cold' and i<450:
            m[:96,1]=t.arange(N)
            m[96:192,0]=t.arange(N)
        y=ans(s,m)
        cut=1+i%2 if i>=450 and mode in ('noise','swap') else None
        h=net.traj(s,m,mode,cut,extra)[-1]
        logits=net.read(h)
        loss=nn.functional.cross_entropy(logits,y)
        optim.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step()
        if (i+1)%50==0:
            history.append((seed,mode,i+1,loss.item(),(logits.argmax(1)==y).float().mean().item()))
    return net,history

def pairs(n=4096,seed=955):
    g=rng(seed)
    s,a=sample(6*n,g)
    _,b=sample(6*n,g)
    _,c=sample(6*n,g)
    c[:,1]=a[:,1]
    aa,bb=ans(s,a),ans(s,b)
    ba=take(a[:,1],take(b[:,0],s))
    ab=take(b[:,1],take(a[:,0],s))
    ca=ans(s,c)
    y=t.stack([aa,ba,ab,bb,ca],1)
    keep=t.where((y.sort(1).values.diff(dim=1)>0).all(1))[0][:n]
    assert len(keep)==n
    return tuple(z[keep] for z in (s,a,b,c,y))

@t.no_grad()
def evaluate(net,seed,mode,save=False):
    net.eval()
    s,a,b,c,y=pairs()
    sa,sb=net.traj(s,a),net.traj(s,b)
    u,v=sample(len(s),rng(2121))
    normal=(net.finish(net.start(u),v,0)==ans(u,v)).float().mean().item()
    rows=[]
    replay={}
    for k in range(T+1):
        noisy=perturb(sa[k],sb[k],rng(101+k))
        for cond,x,context in [('swap',sb[k],a),('noise',noisy,a),('third',sb[k],c),
                               ('same',sa[k],a),('both',sb[k],b)]:
            pred=net.finish(x,context,k)
            if k==0 and cond in ('swap','noise'):
                assert t.equal(pred,net.read(sa[-1]).argmax(1))
            if k==T and cond=='swap':
                assert t.equal(pred,net.read(sb[-1]).argmax(1))
            choice=(pred[:,None]==y).float().mean(0).numpy()
            rows.append([seed,mode,k,cond,normal,*choice,1-choice.sum()])
            replay[cond+str(k)]=pred[:32].numpy()
    if save:
        np.savez_compressed(ROOT/('examples_'+mode+'.npz'),person=s[:32].numpy(),a=a[:32].numpy(),
            b=b[:32].numpy(),c=c[:32].numpy(),paths=y[:32].numpy(),**replay)
    return rows

def run(seeds=SEEDS,out=ROOT):
    archive={}
    allrows,history=[],[]
    start=time.monotonic()
    for seed in seeds:
        for mode in MODES:
            net,hist=train(seed,mode)
            history.extend(hist)
            allrows.extend(evaluate(net,seed,mode,save=seed==40))
            archive.update({f'{seed}_{mode}_{k}':v.numpy() for k,v in net.state_dict().items()})
        print(seed,round(time.monotonic()-start,1),'s',flush=True)
    np.savez_compressed(out/'weights.npz',**archive)
    data=pd.DataFrame(allrows,columns='seed mode step condition ordinary aa ba ab bb ca other'.split())
    curve=pd.DataFrame(history,columns='seed mode update loss train_accuracy'.split())
    return data,curve
def combine(data,curve):
    data.sort_values(['seed','mode','condition','step']).to_csv(ROOT/'runs.csv',index=False)
    curve.sort_values(['seed','mode','update']).to_csv(ROOT/'training.csv',index=False)
if __name__=='__main__':
    combine(*run())
