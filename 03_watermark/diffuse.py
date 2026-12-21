"""Masked diffusion on controlled weather bulletins, with constrained decoding."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(1)
N=6
cities='Минск Гродно Витебск Брест Гомель Могилёв'.split()
weather='ясно солнечно пасмурно облачно дождь ливень туман дымка снег снегопад ветрено ветер'.split()
temp=['+17','+13','+11','+9','−2','+5']

def encode(x):
    pos=torch.arange(N).expand(len(x),N)
    return torch.cat([F.one_hot(pos,N)]+[F.one_hot(x[:,:,i],m+1) for i,m in enumerate([6,6,12])],-1).float()

def train(seed):
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(33,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,24))
    opt=torch.optim.AdamW(net.parameters(),lr=.004)
    for step in range(500):
        c=torch.rand(64,N).argsort(1)
        c[torch.rand(64)<.25]=torch.arange(N)
        y=torch.stack([c,c,2*c+torch.randint(2,c.shape)],2)
        mask=torch.rand(y.shape)<torch.rand(len(c),1,1)
        x=torch.where(mask,torch.tensor([6,6,12]),y)
        logits=net(encode(x)).split([6,6,12],dim=-1)
        loss=sum(F.cross_entropy(v[mask[:,:,i]],y[:,:,i][mask[:,:,i]]) for i,v in enumerate(logits))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net

@torch.no_grad()
def decode(model,seed,schedule,gain,batch=512):
    # Same bits, key directions and noise for all arms within each run
    r=np.random.default_rng(5500+seed)
    key=r.random((batch,N)).argsort(1)
    bits=r.choice([-1,1],batch)
    trend=np.linspace(-1,1,N)
    steer=bits[:,None,None]*trend[None,:,None]*trend[key][:,None,:]
    x=torch.tensor([6,6,12]).repeat(batch,N,1)
    noise=[r.gumbel(size=(batch,N,m)) for m in [6,6,12]]
    if schedule in ['lookahead','wrong']:
        # A single batched counterfactual query for six possible first values
        alternatives=torch.tensor([6,6,12]).repeat(N,N,1)
        alternatives[:,:,1]=torch.arange(N)[:,None]
        cond=model(encode(alternatives))[:,:,:6].softmax(-1).numpy()
        if schedule=='wrong':
            cond=np.roll(cond,1,axis=0)
        steer=np.einsum('bpc,tpc->bpt',steer,cond)
    for i in ([0,1,2] if schedule=='early' else [1,0,2]):
        logits=model(encode(x)).split([6,6,12],dim=-1)[i].numpy()
        logits=logits+noise[i]+(gain*steer if i==int(schedule in ['lookahead','wrong']) else 0.)
        # Global constraint: each city and each value exactly once
        selected=(np.array([linear_sum_assignment(-a)[1] for a in logits]) if i<2
                  else logits.argmax(-1))
        x[:,:,i]=torch.tensor(selected)
    c,t,w=x.numpy().transpose(2,0,1)
    ok=(c==t)&(c==w//2)
    a=np.take_along_axis(key,c,axis=1)
    i,j=np.triu_indices(N,1)
    tau=np.sign(a[:,j]-a[:,i]).mean(1)*bits
    text=' • '.join(f'{cities[h]} {temp[g]}°C, {weather[k]}' for h,g,k in x[0].tolist())
    frame=pd.DataFrame(dict(seed=seed,example=np.arange(batch),schedule=schedule,gain=gain,
                         bit=bits,correct=(tau>0)*1.,valid=ok.mean(1),whole=ok.all(1)*1.,
                         natural_order=(c==np.arange(N)).mean(1)))
    return frame,text

def run():
    frames=[]
    examples=[]
    for seed in range(8):
        model=train(seed)
        for sched in ['early','late','lookahead','wrong']:
            for gain in [0,1,3,6,12,24]:
                d,text=decode(model,seed,sched,gain)
                frames.append(d)
                examples.append([seed,sched,gain,text])
    d=pd.concat(frames,ignore_index=True)
    d.to_csv('diffusion.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(examples,columns=['seed','schedule','gain','text']).to_csv('examples.csv',index=False)
    return d

def summarize(d):
    cols=['correct','valid','whole','natural_order']
    s=d.groupby(['schedule','gain','seed'])[cols].mean()
    s.to_csv('diffusion_seeds.csv')
    g=s.groupby(['schedule','gain'])
    print(g.mean().round(4))
    fig,ax=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for axis,m,title in zip(ax,['correct','whole','natural_order'],['Бит прочитан верно','Все шесть фактов верны','Город на обычной позиции']):
        for sch,n,col in [('early','Сначала город','#0f7566'),('late','Поздно','#b85831'),('lookahead','Прогноз','#395da0'),('wrong','Сбитый прогноз','#917985')]:
            y=g.mean().loc[sch,m]
            axis.errorbar(y.index,y,yerr=g.std().loc[sch,m],marker='x' if sch=='lookahead' else 'o',ls='--' if sch in ['lookahead','wrong'] else '-',label=n,c=col,capsize=3)
        axis.set(xlabel='Сила смещения',title=title,ylim=(-.02,1.02))
    ax[0].legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,-.51),ncol=2)
    fig.savefig('diffusion.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':
    summarize(run())
