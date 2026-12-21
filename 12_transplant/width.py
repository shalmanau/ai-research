"""Exploratory replication. New seeds, narrower recipient and multiple thresholds."""
from experiment import (train, forward, regression, macro, PAIRS, load, ROOT,
                        threadpool_limits, np, pd)
from time import perf_counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def run():
    start=perf_counter()
    rows=[]
    with threadpool_limits(1):
        for ds,offset in [('mnist',30000),('fashion',40000)]:
            (x,y),(xt,yt)=load(ds)
            for i,pair in enumerate(PAIRS):
                seed=offset+i
                rng=np.random.default_rng(seed)
                new=np.array(pair)
                old=np.setdiff1d(np.arange(10),new)
                shared=rng.choice(old,4,replace=False)
                bag=np.stack([rng.permutation(np.flatnonzero(y==k))[:3200] for k in range(10)])
                fit=x[bag[old,3000:3100].ravel()]
                cal=x[bag[old,3100:3200].ravel()]
                X=np.vstack([fit,cal,xt])
                A=train(seed*10,x,y,old,bag[old,:1000].ravel(),(48,32))
                a,_,l=forward(A,X)
                base=old[l[1600:].argmax(1)]
                original=macro(base==yt,yt,old)
                def std(v):
                    return (v-v[:800].mean(0))/np.maximum(v[:800].std(0),1e-6)
                confidence=std(l.max(1)-l.mean(1))
                scores=[]
                for j,k in enumerate(new):
                    classes=np.r_[shared,k]
                    D=train(seed*10+j+1,x,y,classes,bag[classes,1000+j*1000:2000+j*1000].ravel())
                    w,b,u,c,v,d=D
                    r,t=regression(a[:800],forward(D,fit)[0])
                    h=np.maximum(0,a@(u@r.T).T+c+u@t)
                    target=v[-1]-v[:-1].mean(0)
                    impact=target*np.linalg.norm(np.c_[u,c],axis=1)
                    methods={'all':np.arange(64),'positive':np.flatnonzero(impact>0),
                             'top8':np.argsort(-impact)[:8],'absolute8':np.argsort(-abs(impact))[:8],
                             'random8':rng.permutation(64)[:8]}
                    scores.append({key:std(h[:,ix]@target[ix])-confidence for key,ix in methods.items()})
                for key in methods:
                    evidence=np.stack([g[key] for g in scores],axis=1)
                    for alpha in [.005,.025,.10]:
                        threshold=np.quantile(evidence[800:1600],1-alpha,axis=0)
                        test=evidence[1600:]-threshold
                        pred=np.where(test.max(1)>0,new[test.argmax(1)],base)
                        rows.append(dict(dataset=ds,seed=seed,pair='p'+''.join(map(str,new)),
                               method=key,alpha=alpha,new=macro(yt==pred,yt,new),old=macro(yt==pred,yt,old),
                               old_base=original,false_new=np.isin(pred[~np.isin(yt,new)],new).mean()))
            print(ds,round(perf_counter()-start,1),'s',flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'width.csv',index=False)
    return table

def analyze(table):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.labelcolor':'#253e53','text.color':'#142b44','figure.dpi':120})
    assert len(table)==1350 and not table.duplicated(['dataset','method','pair','alpha']).any()
    s=table.groupby(['dataset','method','alpha'])[['new','old','old_base','false_new']].mean()*100
    s.to_csv(ROOT/'width_summary.csv')
    print(s.round(2).to_string())
    fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',sharey=True)
    rows=[]
    for axis,ds in zip(ax,['mnist','fashion']):
        for key,label,col in [('all','Все 64','#2d598a'),('top8','Выбранные 8','#087861'),('random8','Случайные 8','#c15c38')]:
            t=s.loc[(ds,key)]
            axis.plot(t.false_new,t.new,'o-',label=label,c=col)
        axis.set(xlabel='Старые изображения, принятые за новые, %',title='Цифры' if ds=='mnist' else 'Одежда',ylim=(0,100))
        axis.legend(frameon=False,loc='lower right')
        x=table[(table.dataset==ds)&(table.alpha==.025)].pivot(index='pair',columns='method',values='new')
        for ref in ['all','random8','absolute8','positive']:
            diff=(x.top8-x[ref]).values*100
            lo,hi=np.percentile(np.random.default_rng(42).choice(diff,(10000,45)).mean(1),[2.5,97.5])
            rows.append(dict(dataset=ds,reference=ref,delta=diff.mean(),low=lo,high=hi))
    ax[0].set_ylabel('Правильные ответы на новых классах, %')
    fig.suptitle('Цена распознавания новых классов при трёх порогах',fontweight='bold')
    fig.savefig(ROOT/'thresholds.png',dpi=180)
    plt.close(fig)
    contrasts=pd.DataFrame(rows)
    contrasts.to_csv(ROOT/'width_contrasts.csv',index=False)
    print(contrasts.round(2))
if __name__=='__main__':
    analyze(run())
