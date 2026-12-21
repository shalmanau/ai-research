"""Reuses training and sleep methods from the neighbouring study 04."""
import os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'04_sleep'))
import experiment as e
import followup as f
import numpy as np
import pandas as pd
import itertools,copy
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def features(net,g):
    w,b,v,c=[p.detach().numpy() for p in net.parameters()]
    v=v-v.mean(0)
    # A and B identities are known, time and learning rate are excluded
    proj=v@w
    vals={}
    for i,idx in enumerate(g.numpy()):
        a=proj[idx]
        vals.update({f'x{i}_{j}':z for j,z in enumerate([
            np.linalg.norm(a.mean(0)),np.linalg.norm(a-a.mean(0)),(c[idx]-c.mean()).mean(),
            c[idx].std(),np.linalg.norm(v[idx]*np.linalg.norm(w,axis=1)),
            (v[idx]@np.maximum(b+.3*w.sum(1),0)).mean()])})
    return vals

def trajectories(net,x,y,seed,lr):
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    r=torch.Generator().manual_seed(seed)
    for t in range(1,25):
        for j in torch.randperm(len(x),generator=r).split(64):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x[j]),y[j]).backward()
            opt.step()
        if t in (3,6,12,24):
            yield t,copy.deepcopy(net).eval()

@torch.no_grad()
def acc(net,g,d):
    x,y=d
    pred=net(x).argmax(1)
    return np.mean([(pred[torch.isin(y,k)]==y[torch.isin(y,k)]).float().mean().item() for k in g])

def run():
    blocked={tuple(p[0].tolist()) for p in [*e.partitions(),*f.fresh_groups()]}
    options=[(0,)+k for k in itertools.combinations(range(1,10),4) if (0,)+k not in blocked]
    rng=np.random.default_rng(251)
    (x,y),val,test=e.data()
    rows=[]
    for pid,i in enumerate(rng.permutation(len(options))[:50]):
        a=options[i]
        g=torch.tensor([a,tuple(j for j in range(10) if j not in a)])
        if pid%2: g=g.flip(0)
        mask=torch.isin(y,g[0])
        seed=82000+pid
        _,old=next(e.train_trajectory(e.create(seed),x[mask],y[mask],seed,[24]))
        train=pid<30
        for lr in ([.005] if train else [.0025,.005,.01]):
            for t,net in trajectories(copy.deepcopy(old),x[~mask],y[~mask],seed+1,lr):
                gen=torch.Generator().manual_seed(7_000_000+seed)
                targets=g.flatten().repeat_interleave(e.N_DREAM)
                x0=torch.rand(len(targets),64,generator=gen)*.6
                synth=e.dream(net,x0,targets,g,True)
                local=e.replay(net,synth,targets,seed)
                head=f.uniform(net,x0,seed,'head')
                dataset=val if train else test
                rows.append(dict(pid=pid,old='A'+''.join(map(str,g[0].tolist())),lr=lr,epochs=t,
                                local=acc(local,g,dataset),head=acc(head,g,dataset),
                                before=acc(net,g,dataset),**features(net,g)))
    d=pd.DataFrame(rows)
    d.to_csv('runs.csv',index=False)
    return d

def analyze(d):
    tr=d.pid<30
    z=d[~tr].copy()
    z['best']=z[['local','head']].max(axis=1)
    for name,x in [('weights',d.filter(regex='^x').values),('time',np.log2(d[['epochs']].values)),
                   ('dose',np.log2((d.lr*d.epochs).values[:,None]))]:
        y=(d.local-d['head']).to_numpy()
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(x[tr],y[tr])
        z[name+'_choice']=model.predict(x[~tr])>0
        z[name]=np.where(z[name+'_choice'],z.local,z['head'])
    z.to_csv('results.csv',index=False)
    m=['before','head','local','time','dose','weights','best']
    print((100*z.groupby('lr')[m].mean()).round(2))
    t=z[z.lr!=.005].groupby('pid')[m].mean()
    print('shift', (100*t.mean()).round(2))
    for k in ['time','dose','head','local','best']:
        x=100*(t.weights-t[k]).values
        print(k,x.mean().round(2),np.quantile(np.random.default_rng(231).choice(x,(10000,len(x))).mean(1),[.025,.975]).round(2))
    fig,ax=plt.subplots(1,3,figsize=(11,3.8),layout='constrained',sharey=True)
    for axis,(lr,g) in zip(ax,z.groupby('lr')):
        a=g.groupby('epochs')[m].mean()*100
        for k,n,col in zip(['head','local','time','weights','dose'],['Выход','Синтез','Эпохи','Веса','Эпохи × шаг'],['#93a2a3','#595395','#c57835','#107564','#323d51']):
            axis.plot(a.index,a[k],label=n,marker='o',ls='--' if k in ['time','dose'] else '-',color=col)
        axis.set(title='Шаг '+str(lr),xticks=a.index,xlabel='Эпохи на B')
    ax[0].set_ylabel('Средняя точность двух групп, %')
    ax[1].legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,fontsize=8)
    fig.savefig('selector.png',dpi=180)
    plt.close(fig)
    return z
if __name__=='__main__':
    analyze(run())
