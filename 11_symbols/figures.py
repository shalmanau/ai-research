"""Russian figures from the saved measurements."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap

ROOT=Path(__file__).resolve().parent
MODES=['two','three','six','pair','placebo']
LABELS=['2 знака','3 знака','6 знаков','3 + подсказка','3 + перестановка']
COLORS=['#8c97a2','#33638f','#7c559c','#047869','#bb5629']
INK='#172e44'
GRAY='#50667c'
LIGHT='#dfe6ef'

def setup():
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.titlesize':12,
                       'axes.titleweight':'bold','axes.titlepad':14,'text.color':INK,
                       'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
                       'axes.spines.right':False,'axes.spines.top':False,
                       'axes.spines.left':False,'axes.edgecolor':LIGHT,
                       'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})

def make():
    setup()
    results=pd.read_csv(ROOT/'results.csv')
    s=results.groupby('mode').mean(numeric_only=True).loc[MODES]
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.7),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(left=.065,right=.969,bottom=.22,top=.835,wspace=.57)
    a=ax[0]
    for name,color,label in zip(MODES,COLORS,LABELS):
        a.plot([0,1,2],100*s.loc[name,['exact4','exact20','exact100']].values,
               label=label,marker='o',color=color,lw=2.3)
    a.set_xticks([0,1,2],[4,20,100])
    a.set(title='Верные суммы, %',xlabel='Столько цифр в каждом из трёх чисел',ylim=(-3,105),xlim=(-.05,2.1))
    a.grid(axis='y',color=LIGHT)
    a=ax[1]
    a.barh(np.arange(5),12*s.certified,color=COLORS,height=.5)
    for i,m in enumerate(MODES):
        score=int(results.loc[results['mode']==m,'certified'].sum())
        a.text(score+.2,i,f'{score} из 12',va='center',weight='bold',color=COLORS[i])
    a.set(xlim=(0,12.5),title='Проверены все переходы',xlabel='Сетей, верных при любой длине')
    a.set_xticks([0,3,6,9,12])
    a.grid(axis='x',color=LIGHT)
    a.set_yticks(range(5),LABELS)
    a.invert_yaxis()
    fig.legend(loc='lower center',frameon=False,ncol=5)
    fig.savefig(ROOT/'accuracy.png',dpi=180,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)

    h=pd.read_csv(ROOT/'dictionary.csv')
    tm=pd.read_csv(ROOT/'translation.csv')
    fig,ax=plt.subplots(1,3,figsize=(11.8,3.8),gridspec_kw={'width_ratios':[1,1,1.52]})
    fig.subplots_adjust(left=.045,right=.985,bottom=.28,top=.8,wspace=.30)
    for a,seed in zip(ax[:2],[101,103]):
        block=h.query('mode=="pair" and seed==@seed')[['zero','one','two']].values
        a.imshow(block/block.sum(0),vmin=0,vmax=1,cmap=LinearSegmentedColormap.from_list('blend',['#e8f4f2',COLORS[3]]))
        a.set_xticks(range(3),['0','1','2'])
        a.set_yticks(range(3),['A','B','C'])
        for (i,j),val in np.ndenumerate(block):
            a.text(j,i,str(val),ha='center',va='center',weight='bold',color='white' if val else GRAY,fontsize=12)
        a.set(title='Сеть № '+str(seed),xlabel='Нужный перенос')
    a=ax[2]
    order=['random','identity','translated']
    y=tm.query('mode=="pair"')[order].mean().values*100
    a.bar(range(3),y,color=[COLORS[0],COLORS[1],COLORS[3]],width=.56)
    a.set_xticks(range(3),['Случайный\nсловарь','Без\nперевода','По пробе\n0 + 0 + 0'])
    a.set(ylim=(0,117),title='Передача решения, %')
    a.grid(axis='y',color=LIGHT)
    for i,v in enumerate(y):
        a.text(i,v+3,f'{v:.2f}'.replace('.',',')+'%',ha='center',weight='bold')
    fig.text(.49,.04,'Слева — выбор знака на 220 столбцах единиц. Справа — точные суммы при смене сети после десятого разряда.',
             ha='center',fontsize=9.4,color=GRAY)
    fig.savefig(ROOT/'alphabet.png',dpi=180,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)

    repeat=pd.read_csv(ROOT/'repeat.csv')
    w=pd.read_csv(ROOT/'warmup.csv')
    fig,ax=plt.subplots(1,2,figsize=(11.6,4.2))
    fig.subplots_adjust(left=.17,right=.98,bottom=.22,top=.81,wspace=.4)
    for a,df,arms,cols,n,title in [(ax[0],w,['three','pair','placebo'],['plain_ok','warm_ok'],12,'Первая серия, 12 сетей на условие'),
                                   (ax[1],repeat,['three','pair','placebo','mean'],['plain','zero'],10,'Новые запуски, 10 сетей на условие')]:
        t=df.groupby('mode')[cols].sum().loc[arms]
        for j,c in enumerate(cols):
            y=np.arange(len(t))+(j-.5)*.33
            a.barh(y,t[c],color=[COLORS[1],COLORS[3]][j],height=.29,label=['Обычное начало','Сначала 0 + 0 + 0'][j])
            for yy,v in zip(y,t[c]):
                a.text(v+.15,yy,str(int(v)),va='center',weight='bold')
        a.set_xlim(0,n+1.4)
        a.set_xticks(np.arange(0,n+1,2))
        a.set_yticks(range(len(t)),['Без подсказки','Верная','Перемешанная','Средняя'][:len(t)])
        a.set(title=title,xlabel='Сетей без ошибок на любой длине')
        a.invert_yaxis()
        a.grid(axis='x',color=LIGHT)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
    fig.savefig(ROOT/'prefix.png',dpi=180,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
if __name__=='__main__':
    make()
