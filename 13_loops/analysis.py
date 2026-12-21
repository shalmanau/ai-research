"""Model-level estimates. Fraction in raw tables, percentage in summaries."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(n):
    return pd.read_csv(ROOT/f'{n}.csv',float_precision='round_trip')
def tables():
    return [read(n) for n in ('runs','transfer','rotate','timing')]
def summarize(d,r,p,h):
    s=d.groupby(['mode','condition','step'])[['ordinary','aa','ba','ab','bb','ca','other']].mean()*100
    v=r.groupby(['step','method'])[['aa','ba','ab','bb','ca','other']].mean()*100
    q=p.groupby(['excluded','method'])[['box','prize','neither']].mean()/10.24
    u=h.groupby(['mode','step'])[['first','second','decode','first_own','second_own']].mean()*100
    for name,obj in zip(['summary','between','rotations','windows'],[s,v,q,u]):
        obj.to_csv(ROOT/(name+'.csv'))
    seq=np.random.default_rng(81462).integers(0,16,(10000,16))
    stat=[]
    def diff(label,a,b):
        x=(a-b).sort_index()*100
        assert list(x.index)==list(range(40,56)) and x.notna().all()
        lo,hi=np.percentile(x.values[seq].mean(1),[2.5,97.5])
        stat.append([label,x.mean(),lo,hi,(x>0).sum(),x.min(),x.max()])
    def sel(m='base',kind='swap',k=1):
        return d[(d['mode']==m)&(d.condition==kind)&(d.step==k)].set_index('seed')
    def wind(m,k):return h[(h['mode']==m)&(h.step==k)].set_index('seed')
    diff('clean_with_vs_without_curriculum',sel().ordinary,sel('cold').ordinary)
    diff('mixed_vs_noise',sel().ba,sel(kind='noise').ba)
    diff('late_minus_early_donor',sel(k=4).bb,sel().bb)
    for k in range(1,5):
        diff(f'training_swap_vs_noise_step{k}',sel('swap',k=k).aa,sel('noise',k=k).aa)
        diff(f'training_swap_vs_base_step{k}',sel('swap',k=k).aa,sel('base',k=k).aa)
    diff('noise_cost',sel('swap','noise').aa,sel(kind='noise').aa)
    diff('first_read',wind('swap',1)['first'],wind('base',1)['first'])
    diff('last_read',wind('swap',5).second,wind('base',5).second)
    c=pd.DataFrame(stat,columns='comparison difference lo hi positive minimum maximum'.split())
    c.to_csv(ROOT/'contrasts.csv',index=False)
    return s,v,q,u,c
C=['#087765','#34639e','#c85029','#9ca7b1']
def figures(s,v,q,u,c):
    plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'font.size':10,
        'axes.titleweight':'bold','axes.labelcolor':'#234555','text.color':'#193647','axes.edgecolor':'#bac8cf'})
    def done(fig,name):
        fig.savefig(ROOT/(name+'.png'),dpi=175,facecolor='white')
        plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained',sharey=True)
    for a,m,title in zip(ax,['base','swap'],['Училась без подмен','Училась с подменами после шагов 1 и 2']):
        x=s.loc[m,'swap'].loc[1:4,['aa','ba','bb']].copy()
        x['rest']=100-x.sum(1)
        bottom=np.zeros(4)
        for j,(name,lbl) in enumerate(zip(x,['Свой приз','Чужой номер, свой список','Чужой приз','Иное'])):
            a.bar(x.index,x[name],bottom=bottom,color=C[j],label=lbl,width=.75)
            for i,y in enumerate(x[name]):
                if y>=11:a.text(i+1,bottom[i]+y/2,f'{y:.1f}'.replace('.',',')+'%',ha='center',va='center',color='white',weight='bold')
            bottom+=x[name].values
        a.set(xticks=x.index,title=title,ylim=(0,101),xlabel='После какого прохода заменили память')
    ax[0].set_ylabel('Доля пар задач, %')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=4,fontsize=10)
    done(fig,'switch')
    fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained',sharey=True)
    for a,key,title in zip(ax,['first','second'],['Подмена списка людей и ящиков','Подмена списка ящиков и призов']):
        for m,label,col in zip(['base','noise','swap'],['Обычное обучение','С шумом','С подменами'],C):
            a.plot(range(1,6),u.loc[m,key],'-o',label=label,c=col,lw=2.2)
        a.set(ylim=(-3,104),xticks=range(1,6),xlabel='Единственный проход с чужим списком',title=title)
        a.grid(axis='y',alpha=.14)
    ax[0].set_ylabel('Получился ожидаемый смешанный ответ, %')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=3)
    done(fig,'timing')
    fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained',sharey=True)
    for a,ignored,title in zip(ax,[0,1],['Новые задачи','Новые сочетания человека и ящика']):
        x=q.loc[ignored].loc[['box','prize','identical','person','direct']]
        a.set(xlim=(0,101),yticks=range(5),yticklabels=['Общий ящик','Общий приз','Одинаковые задачи','Общий человек','Без перевода'],title=title,xlabel='Доля серий из восьми проверок, %')
        base=np.zeros(5)
        for key,label,col in zip(['box','prize','neither'],['Передан номер','Передан приз','Нет полного совпадения'],[C[1],C[2],'#e1e7eb']):
            a.barh(range(5),x[key],left=base,color=col,label=label,height=.68)
            if key!='neither':
                for i,y in enumerate(x[key]):
                    if y>=15:a.text(base[i]+y*.5,i,f'{y:.1f}'.replace('.',',')+'%',ha='center',va='center',color='white',weight='bold')
            base+=x[key].values
    ax[0].invert_yaxis()
    fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',frameon=False,ncol=3)
    done(fig,'rotate')
if __name__=='__main__':
    objs=summarize(*tables())
    figures(*objs)
    for z in objs[1:]:print(z.round(2).to_string())
