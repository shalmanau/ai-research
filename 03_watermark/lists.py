"""One bit in a list of ten independent facts. Only the order changes."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def score(values,order):
    z=np.take_along_axis(values,order,axis=1)
    i,j=np.triu_indices(z.shape[1],1)
    return np.sign(z[:,j]-z[:,i]).mean(1)

def run():
    data=np.load('measurements.npz')
    out=[]
    B=88
    rng=np.random.default_rng(108)
    for seed in range(32):
        key=np.random.default_rng(7300+seed).normal(size=384)
        bit=rng.permutation(np.repeat([-1,1],B//2))
        rand=rng.random((B,10)).argsort(1)
        edit=rand[:,:7]
        swap=np.tile(np.arange(10),(B,1))
        u,v=rand[:,:2].T
        swap[np.arange(B),u]=v
        swap[np.arange(B),v]=u
        for method in ['semantic','length']:
            def proj(name):
                return ((data[name]@key) if method=='semantic' else data['len'+name]).reshape(B,10)
            en=proj('en1')
            idx=(en*bit[:,None]+rng.random(en.shape)*1e-8).argsort(1)
            for name in ['en1','en2','de1','de2','fr1','fr2','zh1','zh2']:
                obs=proj(name)
                for change,order in [('keep',idx),
                               ('drop3',np.take_along_axis(idx,np.sort(edit,1),axis=1)),
                               ('swap',np.take_along_axis(idx,swap,axis=1)),
                               ('shuffle',np.take_along_axis(idx,rand,axis=1)),
                               ('unmarked',rand)]:
                    a=score(obs,order)*bit
                    out.append(pd.DataFrame(dict(seed=seed,block=np.arange(B),method=method,
                          variant=name,edit=change,bit=bit,tau=a,correct=.5+.5*np.sign(a),detect=(a>=.6)*1.)))
    d=pd.concat(out,ignore_index=True)
    d.to_csv('lists.csv.gz',index=False,float_format='%.6f',compression={'method':'gzip','mtime':0})
    return d

def summary(d):
    # Crossed resampling of projection keys and list IDs
    r=np.random.default_rng(78)
    w=r.multinomial(32,np.ones(32)/32,3000)/32
    v=r.multinomial(88,np.ones(88)/88,3000)/88
    rows=[]
    for group,g in d.groupby(['method','variant','edit']):
        row=dict(zip(['method','variant','edit'],group))
        for m in ['correct','detect']:
            z=g.pivot(index='seed',columns='block',values=m).values
            row[m]=z.mean()
            row[m+'_low'],row[m+'_high']=np.quantile(((w@z)*v).sum(1),[.025,.975])
        rows.append(row)
    s=pd.DataFrame(rows)
    s.to_csv('summary.csv',index=False)
    print(s.query("edit=='keep' or (variant=='zh2' and method=='semantic')").round(3).to_string(index=False))
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for axis,metric,title in zip(ax,['correct','detect'],['Точность чтения бита','Доля с подписанным τ ≥ 0,60']):
        for method,change,label,c in [('semantic','keep','Смысл','#097565'),
                ('length','keep','Длина','#bd592f'),('semantic','drop3','Смысл, убраны 3 пункта','#475c9d'),
                ('semantic','unmarked','Без знака','#889197')]:
            t=s[(s.method==method)&(s.edit==change)].set_index('variant').loc[['en1','en2','fr1','fr2','de1','de2','zh1','zh2']]
            axis.errorbar(t.index,t[metric],yerr=[t[metric]-t[metric+'_low'],t[metric+'_high']-t[metric]],color=c,marker='o',label=label,capsize=2)
        axis.set(ylim=(-.03,1.04),title=title,xlabel='Язык и вариант предложения')
        axis.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2)
    fig.savefig('lists.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    summary(run())
