"""Recurrent computation under a common batch budget. CPU only."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path
from time import process_time

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

T=8
SEEDS=range(10)
ROOT=Path(__file__).parent

def chain_data(seed, n, equal, flip=False):
    """x_i is the local input at node i. d, available, and y are NOT router inputs."""
    rng=np.random.default_rng(seed)
    y=rng.integers(2,size=n)
    available=rng.integers(2,size=n)
    d=rng.integers(1,T+1,size=n)
    reliability=.70 if equal else .60+.20*available
    clue=y^(rng.random(n)>reliability)
    x=np.zeros((n,T+1,4),dtype='float32')
    x[:,0,0]=2*clue-1
    x[:,0,1]=(2*available-1)*(-1 if flip else 1)
    x[np.arange(n),d,2]=available*(2*y-1)
    x[:,:,3]=2*rng.integers(2,size=(n,T+1))-1
    return torch.tensor(x),torch.tensor(y),available,d

class Chain(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.init=nn.Linear(4,width)
        self.block=nn.Linear(2*width+4,width)
        self.readout=nn.Linear(width,2)

    def start(self,x):
        return torch.tanh(self.init(x))

    def step(self,x,h):
        right=F.pad(h[:,1:,:],(0,0,0,1))
        return torch.tanh(self.block(torch.cat([x,h,right],-1)))

    def observe(self,h):
        return h[:,0]

class DigitNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.init=nn.Linear(64,width)
        self.block=nn.Linear(width,width)
        self.readout=nn.Linear(width,10)

    def start(self,x):
        return torch.relu(self.init(x))

    def step(self,x,h):
        return h+.25*torch.tanh(self.block(h))

    def observe(self,h):
        return h

def run_all(model,x):
    states=[]
    h=model.start(x)
    for t in range(T+1):
        states.append(model.observe(h))
        if t<T:
            h=model.step(x,h)
    z=torch.stack(states,1)
    return z,model.readout(z)

def fit(model,x,y,iterations,lr):
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for _ in range(iterations):
        i=torch.randint(len(y),(128,))
        _,scores=run_all(model,x[i])
        loss=F.cross_entropy(scores.flatten(0,1),y[i].repeat_interleave(T+1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    model.eval()
    return model

def features(h,logits,hidden):
    top=torch.softmax(logits,-1).topk(2).values
    c=top[:,0].numpy().astype('float64')
    margin=c-top[:,1].numpy()
    cols=[c,c**2,c**3,margin,margin**2]
    if hidden:
        u=h.numpy().astype('float64')
        cols.extend(u.T)
        cols.extend((u**2).T)
    return np.stack(cols,1)

@torch.no_grad()
def train_gate(model,data,hidden):
    """Offline regression of the signed gain in correctness at t=T vs t."""
    x,y,*_=data
    h,logits=run_all(model,x)
    ok=(logits.argmax(-1)==y[:,None]).numpy().astype(float)
    head=[]
    for t in range(T):
        f=features(h[:,t],logits[:,t],hidden)
        g=ok[:,T]-ok[:,t]
        mu=f.mean(0)
        sigma=f.std(0)+1e-4
        f=(f-mu)/sigma
        # Ridge with an unpenalized intercept. Regularization fixed across all datasets.
        w=np.linalg.solve(f.T@f+len(x)*.1*np.eye(f.shape[1]),f.T@(g-g.mean()))
        head.append((w/sigma,g.mean()-mu@(w/sigma)))
    return head

def quota(n,t):
    # Identical ex ante schedule for every router, including the digits dataset.
    return round(.5*n*(T-t)/T)

@torch.no_grad()
def adaptive(model,data,mode,head=None):
    """Actually shrink the active batch; the score never sees future states or labels."""
    x=data[0]
    n=len(x)
    h=model.start(x)
    idx=np.arange(n)
    pred=np.full(n,-1)
    depth=np.zeros(n,dtype=int)
    for t in range(T+1):
        z=model.observe(h)
        logits=model.readout(z)
        pred[idx]=logits.argmax(-1).numpy()
        depth[idx]=t
        if t==T:
            break
        if mode=='uncertainty':
            score=-torch.softmax(logits,-1).max(-1).values.numpy()
        elif mode=='cue':
            score=x[:,0,1].numpy()-2*(torch.softmax(logits,-1).max(-1).values.numpy()>.95)
        else:
            w,b=head[t]
            score=features(z,logits,mode=='gain_state')@w+b
        # Use fixed sample order as tiebreaker. Examples are independently randomized.
        keep=np.lexsort((idx,-score))[:quota(n,t)]
        idx=idx[keep]
        x=x[keep]
        h=model.step(x,h[keep])
    assert depth.sum()==sum(quota(n,t) for t in range(T))
    return pred,depth

@torch.no_grad()
def evaluate(model,data,heads,scenario,seed,width):
    x,y,available,d=data
    _,logits=run_all(model,x)
    pred=logits.argmax(-1).numpy()
    ok=pred==y.numpy()[:,None]
    n=len(y)
    rows=[]
    def record(label,correct,depth,shuf=None):
        rows.append(dict(scenario=scenario,seed=seed,width=width,
            params=sum(p.numel() for p in model.parameters()),policy=label,
            accuracy=correct.mean(),steps=depth.mean(),shuffled=shuf,
            steps_signal=depth[available==1].mean() if d is not None else None,
            steps_noise=depth[available==0].mean() if d is not None else None,
            reached=(depth[available==1]>=d[available==1]).mean() if d is not None else None,
            rescued=np.mean(correct.astype(float)*(1-ok[:,0])),
            harmed=np.mean((1-correct.astype(float))*ok[:,0])))
    for t in range(T+1):
        record('fixed_'+str(t),ok[:,t],np.full(n,t))
    budget=sum(quota(n,t) for t in range(T))/n
    lo=int(budget)
    record('fixed_mix',ok[:,lo]*(1-budget+lo)+ok[:,lo+1]*(budget-lo),np.full(n,budget))
    if d is not None:
        rows[-1]['reached']=np.clip(budget+1-d[available==1],0,1).mean()
    for mode in list(heads)+['uncertainty']+(['cue'] if d is not None else []):
        answers,depth=adaptive(model,data,mode,heads.get(mode))
        shuf=np.bincount(depth,minlength=T+1)/n@ok.mean(0)
        record(mode,answers==y.numpy(),depth,shuf)
    for row in rows:
        mode=row['policy']
        dim=5+(2*width if mode=='gain_state' else 0) if mode.startswith('gain') else 0
        row['params_total']=row['params']+T*(dim+1) if dim else row['params']
        initial=64*width if d is None else 9*4*width
        step=width**2 if d is None else 9*(4+2*width)*width
        output=(10 if d is None else 2)*width
        adapt=not mode.startswith('fixed')
        mac=initial+row['steps']*step+(row['steps']+1 if adapt else 1)*output
        row['linear_mac']=mac+dim*(1+row['steps']-quota(n,T-1)/n)
    return rows

def study(seed,width,equal):
    torch.manual_seed(9000+seed)
    x,y,*_=chain_data(10_000+seed,20000,equal)
    model=fit(Chain(width),x,y,450,.009)
    cal=chain_data(20_000+seed,4096,equal)
    heads={k:train_gate(model,cal,k=='gain_state') for k in ['gain_score','gain_state']}
    rows=[]
    for flip in ([False,True] if equal else [False]):
        test=chain_data(30_000+seed,4096,equal,flip)
        scenario='flipped' if flip else 'equal' if equal else 'decoy'
        rows+=evaluate(model,test,heads,scenario,seed,width)
    return rows

def digits_study(seed,width=48):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    torch.manual_seed(40_000+seed)
    x,y=load_digits(return_X_y=True)
    tr,aux=train_test_split(np.arange(len(y)),test_size=.40,stratify=y,random_state=51_000+seed)
    cal,test=train_test_split(aux,test_size=.50,stratify=y[aux],random_state=52_000+seed)
    x=torch.tensor(x/16,dtype=torch.float32)
    y=torch.tensor(y)
    model=fit(DigitNet(width),x[tr],y[tr],350,.004)
    heads={k:train_gate(model,(x[cal],y[cal]),k=='gain_state') for k in ['gain_score','gain_state']}
    return evaluate(model,(x[test],y[test],None,None),heads,'digits',seed,width)

def run():
    start=process_time()
    rows=[]
    for seed in SEEDS:
        for w in [8,24]:
            for equal in [True,False]:
                rows+=study(seed,w,equal)
        rows+=digits_study(seed)
        print(f'seed={seed}, CPU {process_time()-start:.1f} s',flush=True)
    raw=pd.DataFrame(rows)
    raw.to_csv(ROOT/'results.csv',index=False)
    return raw

if __name__=='__main__':
    run()
