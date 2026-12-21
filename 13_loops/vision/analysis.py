"""Aggregate over model training runs; never bootstrap individual digits."""
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
LABELS={'shared':'Общий блок · 64','separate':'Разные · 64','compact':'Разные · 37'}
COLORS=['#007765','#B84C28','#60589D']
def read():
    return [pd.read_csv(ROOT/f'{name}.csv') for name in ['counts','common','examples','extra']]

def summarize(counts,common,examples,extra):
    d=counts.copy()
    d['accuracy']=100*d.correct/d.n
    d['donor']=100*d.donor_answer/d.n
    d['back_pct']=100*d.back/d.broken.where(d.broken>0)
    d['donor_pct']=100*d.switched/d.broken.where(d.broken>0)
    s=d.groupby(['model','cut','route','step'])[['both','broken','accuracy','donor','back_pct','donor_pct']].mean()
    s.to_csv(ROOT/'summary.csv')
    c=common.copy()
    c['back_pct']=100*c.back/c.broken
    e=extra.copy()
    e['error_pct']=100*e.wrong/e.n
    e['chosen_pct']=100*e.chosen/e.n
    def rate(m,cut,r,frame=c):
        z=frame[(frame.model==m)&(frame.cut==cut)&(frame.route==r)]
        if 'step' in z:z=z[z.step==6]
        return z.set_index('seed').back_pct
    def error(m,r):
        return e[(e.model==m)&(e.route==r)].set_index('seed').error_pct
    rng=np.random.default_rng(8149)
    samples=rng.integers(10,size=(20000,10))
    contrasts=[]
    def add(name,a,b):
        diff=(a-b).sort_index().to_numpy()
        assert len(diff)==10 and np.isfinite(diff).all()
        lo,hi=np.percentile(diff[samples].mean(1),[2.5,97.5])
        contrasts.append(dict(name=name,left=a.mean(),right=b.mean(),delta=diff.mean(),low=lo,high=hi,positive=(diff>0).sum()))
    for m in LABELS:
        add('read_vs_off_'+m,rate(m,'half','original',d),rate(m,'half','off',d))
        add('first_vs_last_'+m,rate(m,'full','first',d),rate(m,'full','last',d))
    for m in ['separate','compact']:
        for cut in ['half','full','noise']:
            add(cut+'_shared_vs_'+m,rate('shared',cut,'original'),rate(m,cut,'original'))
        for r in ['early','center','late','one_early','one_center','one_late']:
            add('mistakes_'+r+'_vs_'+m,error('shared',r),error(m,r))
    v=pd.DataFrame(contrasts).set_index('name')
    v.to_csv(ROOT/'contrasts.csv')
    return s,c,e,v

def draw(s,c,e,v):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.labelcolor':'#253e53','text.color':'#142b44','figure.dpi':120})
    def plot2(filename,title,sub,lines,names,xticks,labels,ylim,ylab,legend_loc):
        fig,axes=plt.subplots(1,2,figsize=(10,4.35))
        fig.subplots_adjust(bottom=.24,top=.76,left=.08,right=.98,wspace=.16)
        for i,ax in enumerate(axes):
            ax.set_title(sub[i],fontsize=11.2,pad=11)
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#d9e3e3')
            ax.set_ylim(*ylim);ax.set_xticks(xticks,labels)
            ax.set_xlim(min(xticks)-.12,max(xticks)+.17)
            ax.tick_params(length=0,pad=6)
            if not i:ax.set_ylabel(ylab)
            for k,(name,col) in enumerate(zip(names,COLORS)):
                ax.plot(xticks,lines(i,name),'-o',color=col,label=names[name],lw=2.3,ms=5)
        fig.suptitle(title,fontsize=14,y=.96,fontweight='bold')
        fig.legend(*axes[0].get_legend_handles_labels(),loc=legend_loc,frameon=False,ncol=len(names),bbox_to_anchor=(.5,.008))
        fig.savefig(ROOT/filename,dpi=180)
        plt.close(fig)
    def curve(i,r):
        return s.loc[('shared',['half','full'][i],r),'back_pct'].to_numpy()
    plot2('return.png','Когда после подмены возвращается правильный ответ?',
          ['Заменили 32 числа из 64','Заменили все 64 числа'],curve,
          {'original':'Своя картинка','off':'Вход закрыт','donor':'Чужая картинка'},
          [3,4,5,6],['Сразу','Шаг 4','Шаг 5','Шаг 6'],(-4,104),'Возврат среди испорченных ответов, %','lower center')
    a=c.groupby(['model','cut','route']).back_pct.mean()
    b=e.groupby(['model','route']).error_pct.mean()
    def once(i,m):
        if i==0:return [a[m,'full',r] for r in ['first','middle','last']]
        return [b[m,r] for r in ['one_early','one_center','one_late']]
    plot2('timing.png','Картинка доступна на одном из трёх оставшихся шагов',
          ['Чужая память + своя картинка\nВернули верный ответ, %','Своя память + чужая картинка\nПотеряли верный ответ, %'],
          once,LABELS,[4,5,6],['На 4-м','На 5-м','На 6-м'],(-4,104),'Доля примеров, %','lower center')
    tradeoff(e)

def tradeoff(e):
    with plt.rc_context({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'bold','axes.labelcolor':'#253e53','text.color':'#142b44','figure.dpi':120}):
        f,axes=plt.subplots(1,2,figsize=(10.5,3.8))
        f.subplots_adjust(left=.18,right=.97,bottom=.22,top=.67,wspace=.16)
        f.suptitle('Одни и те же пары цифр, два разных вмешательства',fontsize=14,y=.98,fontweight='bold')
        for k,(ax,key,color) in enumerate(zip(axes,['replaced','late'],['#047565','#b94624'])):
            ax.set_title(['Подмена памяти после шага 3\nВернули ответ, %','Подмена картинки на шаге 6\nПотеряли ответ, %'][k],fontsize=11.2,pad=12)
            ax.set_xlim(-2,106)
            ax.set_ylim(-.48,2.52)
            ax.set_xticks(np.arange(0,101,20))
            ax.set_yticks([2,1,0],list(LABELS.values()) if not k else ['','',''])
            ax.tick_params(length=0,pad=6)
            ax.spines['left'].set_visible(False)
            ax.grid(axis='x',color='#d9e3e3')
            ax.set_axisbelow(True)
            for i,model in enumerate(LABELS):
                x=e.loc[(e.model==model)&(e.route==key),'error_pct'].to_numpy()
                if not k:x=100-x
                y=2-i
                ax.plot([x.min(),x.max()],[y,y],color=color,lw=1.5,zorder=1)
                ax.scatter(x,y+np.linspace(-.10,.10,len(x)),s=19,color=color,alpha=.52,lw=0)
                ax.scatter([x.mean()],[y],s=56,color=color,edgecolor='white',linewidth=1,zorder=3)
                dx,align=(-5,'right') if not k else (5,'left')
                anchor=x.min() if not k else x.max()
                ax.text(anchor+dx,y,f'{x.mean():.2f}'.replace('.',','),color=color,fontweight='bold',va='center',ha=align)
        f.text(.5,.034,'Малая точка — один запуск, крупная — среднее по десяти. 64 и 37 — число координат памяти.',ha='center',fontsize=9)
        f.savefig(ROOT/'tradeoff.png',dpi=180)
        plt.close(f)

if __name__=='__main__':
    s,c,e,v=summarize(*read())
    draw(s,c,e,v)
    print(v.round(2).to_string())
