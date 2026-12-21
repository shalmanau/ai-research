"""One row per classifier per output. Inputs never enter the inspector."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import ndtr
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(1)
N=10

def inspect(params, invariant=True):
    """Features of each output, including closed-form expected logits."""
    w,b,v,c=params
    if invariant:
        v=v-v.mean(0)
        c=c-c.mean()
        scale=np.linalg.norm(np.c_[w,b],axis=1).clip(1e-10)
        w,b,v=w/scale[:,None],b/scale,v*scale
    feats=[c,v.mean(1),v.std(1),v.max(1),v.min(1),np.linalg.norm(v,axis=1),
           np.linalg.norm(v@w,axis=1),v@b]
    # Expected scores under two fixed reference Gaussian distributions
    for mu,sd in [(0.,1.),(.3,.35)]:
        m=w.sum(1)*mu+b
        s=sd*np.linalg.norm(w,axis=1).clip(1e-10)
        a=m*ndtr(m/s)+s*np.exp(-.5*(m/s)**2)/np.sqrt(2*np.pi)
        feats.extend([v@a+c,np.linalg.norm(v*a,axis=1)])
    f=np.stack(feats,axis=1)
    return np.c_[f,(f-f.mean(0))/(f.std(0)+1e-7)]

def transform(params,rng):
    w,b,v,c=params
    p=rng.permutation(len(b))
    z=np.exp(rng.uniform(-2,2,len(b)))
    return w[p]*z[:,None],b[p]*z,v[:,p]/z+rng.normal(0,.35,(1,len(b))),c+.7

def base(data,seed,width,optim,scarce,epochs,balanced):
    x,y,xt,yt=data
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    ids=np.concatenate([rng.choice(np.flatnonzero(y==k),100,replace=False) for k in range(N)])
    # equal number of examples across conditions (906)
    if balanced:
        ids=np.concatenate([g[:90+(i<6)] for i,g in enumerate(ids.reshape(10,100))])
    else:
        ids=np.delete(ids,np.arange(100*scarce+6,100*scarce+100))
    net=nn.Sequential(nn.Linear(64,width),nn.ReLU(),nn.Linear(width,N))
    opt=(torch.optim.Adam(net.parameters(),lr=.01) if optim=='Adam'
         else torch.optim.SGD(net.parameters(),lr=.08,momentum=.85))
    for _ in range(epochs):
        for j in torch.tensor(ids)[torch.randperm(len(ids))].split(96):
            loss=nn.functional.cross_entropy(net(x[j]),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
    params=[p.detach().numpy().astype(float) for p in net.parameters()]
    other=transform(params,rng)
    def prob(p):
        w,b,v,c=p
        return torch.softmax(torch.tensor(np.maximum(xt.numpy()@w.T+b,0)@v.T+c),1).numpy()
    a=prob(params)
    err=np.abs(a-prob(other)).max()
    rec=np.array([(a.argmax(1)[yt==k]==k).mean() for k in range(N)])
    return params,other,err,rec

def zoo():
    x,y=load_digits(return_X_y=True)
    x,xt,y,yt=train_test_split(x/16,y,test_size=.30,random_state=33,stratify=y)
    data=torch.FloatTensor(x),torch.LongTensor(y),torch.FloatTensor(xt),yt
    rows=[]
    for group,n,width,opt,start in [('train',300,32,'Adam',1000),('ID',120,32,'Adam',2000),
                                    ('wide',120,64,'Adam',3000),('SGD',120,32,'SGD',4000),
                                    ('balanced',120,32,'Adam',2000)]:
        for i in range(n):
            seed=start+i
            scarce=i%10
            epochs=(4,9,18)[(i//10)%3]
            p,q,err,rec=base(data,seed,width,opt,scarce,epochs,group=='balanced')
            f=pd.DataFrame(dict(group=group,seed=seed,epochs=epochs,digit=np.arange(N),
                                target=(np.arange(N)==scarce).astype(int),recall=rec,prob_error=err))
            for key,weights,inv in [('inv',p,True),('raw',p,False),('inv2',q,True),('raw2',q,False)]:
                a=inspect(weights,inv)
                f=pd.concat([f,pd.DataFrame(a,columns=[f'{key}_{k}' for k in range(a.shape[1])])],axis=1)
            rows.append(f)
        print(group,n,flush=True)
    return pd.concat(rows,ignore_index=True)

def evaluate(df):
    tr=df.group=='train'
    def arr(key):
        return df.filter(regex='^'+key+'_').values
    print('max invariant error',abs(arr('inv')-arr('inv2')).max())
    for key in ['inv','raw']:
        xs=arr(key)
        for task in ['target','recall']:
            cls=MLPClassifier if task=='target' else MLPRegressor
            models=[]
            for rnd in [7,11,13]:
                model=make_pipeline(StandardScaler(),cls(hidden_layer_sizes=(24,12),activation='tanh',
                    max_iter=500,random_state=rnd,early_stopping=False))
                model.fit(xs[tr],df[task][tr])
                models.append(model)
            for tag in [key,key+'2']:
                x=arr(tag)
                df[tag+task]=np.mean([m.predict_proba(x)[:,1] if task=='target' else
                                     m.predict(x).clip(0,1) for m in models],axis=0)
    df['bias']=-df.raw_0
    df['norm']=-df.raw_5
    df['moment']=-df.inv_10
    df['constantrecall']=df.recall[tr].mean()
    df.to_csv('features.csv.gz',index=False,compression={'method':'gzip','mtime':0},float_format='%.10g')
    res=[]
    for (group,seed),g in df[~tr].groupby(['group','seed']):
        k=g.target.values.argmax()
        row=dict(group=group,seed=seed,epochs=g.epochs.iloc[0],digit=k,actual=g.recall.mean(),
                 rare=g.recall.iloc[k],others=g.recall[g.digit!=k].mean())
        for m in ['bias','norm','moment','invtarget','rawtarget','inv2target','raw2target']:
            row[m]=int(g[m].values.argmax()==k)
        for m in ['inv','raw','inv2','raw2','constant']:
            y=g[m+'recall']
            row[m+'_quality']=y.mean()
            row[m+'_mae']=abs(y-g.recall).mean()
            row[m+'_qerr']=abs(y.mean()-g.recall.mean())
        res.append(row)
    d=pd.DataFrame(res)
    d.to_csv('results.csv',index=False)
    summary=d.groupby('group').mean().drop(columns=['seed','digit','epochs'])
    for k,g in d.groupby('group'):
        summary.loc[k,'rho']=spearmanr(g.actual,g.inv_quality).statistic
    print(summary.T.round(4))
    summary.to_csv('summary.csv')
    return d

def plot(d):
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    names=['ID','wide','SGD','balanced']
    s=d.groupby('group').mean().loc[names]
    colors=['#5f728a','#c46032','#147572','#8c5391']
    for i,(ms,title) in enumerate([(['bias','norm','moment','invtarget'],'Поиск дефицитной цифры'),
                                  (['rawtarget','raw2target','invtarget','inv2target'],'После замены параметров')]):
        t=s[ms].copy()
        t.columns=(['смещение','норма','ожидание','метасеть'] if not i else
                   ['сырые','сырые после','инвар.','инвар. после'])
        t.plot.bar(ax=ax[i],color=colors,rot=0,width=.8)
        ax[i].axhline(.1,ls=':',c='k')
        ax[i].set(ylim=(0,1.05),xlabel='',title=title,ylabel='Доля успеха')
        ax[i].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.10),ncol=2)
    for name,color in zip(names,colors):
        a=d[d.group==name]
        ax[2].scatter(a.actual,a.inv_quality,s=10,alpha=.6,label=name,c=color)
    ax[2].plot([.5,1],[.5,1],':k')
    ax[2].set(xlabel='Истинная средняя полнота',ylabel='Прогноз',title='Оценка качества по весам')
    ax[2].legend(fontsize=8)
    fig.savefig('diagnostics.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    plot(evaluate(zoo()))
