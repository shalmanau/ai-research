"""Generate statistics and illustrations. No training and no data download."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import ROOT,NAMES

MAIN={'reject':'Только неуверенность','copy_head':'Копия выхода','direct':'Прямая пересадка',
      'shuffled':'Перепутанные картинки','within':'Перестановка внутри класса',
      'rotate':'Поворот признаков','aligned':'Согласованные 64','random8':'Случайные 8',
      'top8':'Выбранные 8','linear':'Только линейная оценка',
      'hybrid':'8 и поправка','two_donors':'Два полных донора'}
CONTRASTS=[('aligned','direct'),('aligned','shuffled'),('aligned','within'),
           ('aligned','rotate'),('top8','random8'),('top8','linear'),
           ('hybrid','top8'),('hybrid','linear'),('hybrid','random_hybrid'),
           ('hybrid','aligned'),('aligned','two_donors'),('aligned','reject'),('aligned','noise1'),('aligned','noise2'),('aligned','no_images1'),('aligned','no_images2')]
METRICS=['new','old','false_new','binary','wrong_names','all_classes','old_base','joint_new','joint_old']
def summarize(d):
    assert not d.duplicated(['dataset','pair','method']).any()
    assert d[METRICS].notna().all().all() and (d[METRICS].values>=0).all()
    assert np.allclose(d.all_classes,.2*d.new+.8*d.old)
    assert (d.old<=d.old_base+1e-8).all() and (d.new+d.wrong_names<=1+1e-8).all()
    assert d.groupby(['dataset','method']).size().eq(45).all()
    summary=d.groupby(['dataset','method'])[METRICS].mean()*100
    summary['old_loss']=summary.old_base-summary.old
    summary.to_csv(ROOT/'summary.csv')
    rows=[]
    for dataset,x in d.groupby('dataset'):
        boot=np.random.default_rng(42).integers(45,size=(10000,45))
        for metric in ['new','old','binary']:
            p=x.pivot(index='pair',columns='method',values=metric)*100
            for m,k in CONTRASTS+([('aligned','wrong_names'),('hybrid','wrong_names')] if metric=='new' else []):
                ref=(x[x.method==m].set_index('pair').wrong_names*100 if k=='wrong_names' else p[k])
                diff=(p[m]-ref).values
                lo,hi=np.percentile(diff[boot].mean(1),[2.5,97.5])
                rows.append(dict(dataset=dataset,metric=metric,method=m,reference=k,delta=diff.mean(),low=lo,high=hi,
                                 wins=(diff>0).sum(),losses=(diff<0).sum(),n=len(diff)))
    contrasts=pd.DataFrame(rows)
    contrasts.to_csv(ROOT/'contrasts.csv',index=False)
    return summary,contrasts

def draw(d,s):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.labelcolor':'#253e53','text.color':'#142b44','figure.dpi':120})
    colors=['#067568','#ca5d38']
    fig,ax=plt.subplots(1,2,figsize=(11,6),layout='constrained',sharey=True)
    order=list(MAIN)
    for j,key in enumerate(['new','old']):
        for a,data in enumerate(['mnist','fashion']):
            vals=s.loc[data].loc[order,key].values
            y=np.arange(len(order))+(a-.5)*.33
            ax[j].barh(y,vals,height=.31,color=colors[a],label=['Цифры','Одежда'][a])
            for yy,v in zip(y,vals):
                ax[j].text(v+1,yy,f'{v:.1f}',va='center',fontsize=8)
        ax[j].set_xlim(0,110)
        ax[j].set_xticks(range(0,101,20))
        ax[j].set_xlabel('Правильных ответов, %')
        ax[j].set_title(['Два новых класса','Восемь прежних классов'][j])
        ax[j].set_yticks(range(len(order)),labels=list(MAIN.values()))
    ax[0].invert_yaxis()
    fig.suptitle('Выбор среди десяти ответов   /   Среднее по 45 парам',fontsize=14,fontweight='bold')
    ax[0].legend(loc='upper right',frameon=False)
    fig.savefig(ROOT/'transfer.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout='constrained',sharey=True)
    for a,data in enumerate(['mnist','fashion']):
        z=s.loc[data]
        for j,key in enumerate(['top','random']):
            sizes=[2,4,8,16,32]
            vals=[z.loc[key+str(k),'new'] for k in sizes]+[z.loc['aligned','new']]
            ax[a].plot(sizes+[64],vals,'o-',color=colors[j],label=['По вкладу','Случайно'][j],lw=2)
        ax[a].axhline(z.loc['linear','new'],ls='--',c='#7f6d9d',label='Без пересадки, линейная оценка')
        ax[a].set_xscale('log',base=2)
        ax[a].set_xticks(sizes+[64],labels=sizes+[64])
        ax[a].set(title=['Цифры','Одежда'][a],xlabel='Нейронов от каждого донора',ylim=(0,100))
        ax[a].legend(loc='lower right',frameon=False,fontsize=8)
    ax[0].set_ylabel('Новые классы, % верных среди десяти')
    fig.savefig(ROOT/'budget.png',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,5.8),layout='constrained')
    for axis,data in zip(ax,['mnist','fashion']):
        x=d[(d.dataset==data)&(d.method=='aligned')]
        arr=np.full((10,10),np.nan)
        for row in x.itertuples():
            i,j=map(int,row.pair[1:])
            arr[i,j],arr[j,i]=100*row.first,100*row.second
        im=axis.imshow(arr,cmap='YlGnBu',vmin=0,vmax=100)
        for i,j in zip(*np.where(np.isfinite(arr))):
            axis.text(j,i,str(round(arr[i,j])),ha='center',va='center',fontsize=8,
                      color='white' if arr[i,j]>55 else '#162c42')
        axis.set_yticks(range(10),labels=NAMES[data])
        axis.set_xticks(range(10),labels=NAMES[data],rotation=45,ha='right')
        axis.set_xlabel('Второй новый класс')
    ax[0].set_ylabel('Какой класс проверяем')
    fig.suptitle('Как часто узнаётся класс из строки после пересадки 64 нейронов, %',fontweight='bold',fontsize=13)
    fig.savefig(ROOT/'pairs.png',dpi=180)
    plt.close(fig)

def check_saved(dataset,xt):
    """The exported hybrid classifier needs neither donor nor training images."""
    from experiment import forward,eval_branch
    z=np.load(ROOT/(dataset+'_example.npz'))
    a,h,l=forward([z[f'a{i}'] for i in range(6)],xt)
    l-=l.mean(1,keepdims=True)
    new=np.stack([eval_branch([z[f'b{j}_{i}'] for i in range(5)],a,h)
                  for j in range(2)],axis=1)
    scores=np.column_stack(((l-z['old_mean'])/z['old_sd'],(new-z['mean'])/z['sd']-z['threshold']))
    pred=np.r_[z['old'],z['new']][scores.argmax(1)]
    assert np.array_equal(pred,z['test_pred'])
    return pred

if __name__=='__main__':
    d=pd.read_csv(ROOT/'results.csv')
    s,c=summarize(d)
    draw(d,s)
    print(s.round(2).to_string())
    print(c[c.metric=='new'].round(2).to_string(index=False))
