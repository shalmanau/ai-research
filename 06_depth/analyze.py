"""Summaries and paired differences. All computations use seed-level units."""
from experiment import ROOT, np, pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIELDS=['accuracy','steps','shuffled','steps_signal','steps_noise','reached','rescued','harmed','params_total','linear_mac']

def summarize(raw):
    assert not raw.duplicated(['scenario','width','seed','policy']).any()
    assert len(raw)==970
    assert np.allclose(raw.loc[~raw.policy.str.startswith('fixed_'),'steps'],2.25)
    pivot=raw.pivot(index=['scenario','width','seed'],columns='policy',values='accuracy')
    g=raw.groupby(['scenario','width','policy'])
    summary=g[FIELDS].mean()
    summary['sd']=g.accuracy.std()
    summary.reset_index(inplace=True)
    paired=[]
    def add(s,w,control,d):
        pp=d.to_numpy()*100
        assert np.isfinite(pp).all() and len(pp)==10
        paired.append(dict(scenario=s,width=w,control=control,diff_pp=pp.mean(),
            sd_pp=pp.std(ddof=1),min_pp=pp.min(),max_pp=pp.max(),wins=int((pp>0).sum())))
    for (s,w),part in pivot.groupby(level=[0,1]):
        part=part.droplevel([0,1])
        for method in ['fixed_mix','uncertainty','gain_score','cue','fixed_8']:
            if method=='cue' and s=='digits':
                continue
            add(s,w,method,part.gain_state-part[method])
        shuf=raw.query("scenario == @s and width == @w and policy=='gain_state'").set_index('seed').shuffled
        add(s,w,'shuffled',part.gain_state-shuf)
        if w==8:
            large=pivot.loc[(s,24)]
            add(s,w,'wide_0',part.gain_state-large.fixed_0)
            add(s,w,'wide_2',part.gain_state-large.fixed_2)
    pairdf=pd.DataFrame(paired)
    summary.to_csv(ROOT/'summary.csv',index=False)
    pairdf.to_csv(ROOT/'paired.csv',index=False)
    return summary,pairdf

NAMES={'equal':'Равная надёжность','decoy':'Ловушка уверенности','flipped':'Инверсия маркера','digits':'Рукописные цифры'}
METHODS={'fixed_mix':'Смесь 2 и 3','uncertainty':'Неуверенность','gain_score':'Выигрыш по выходу',
         'gain_state':'Выигрыш по состоянию','cue':'Простое правило','fixed_8':'Все 8 шагов'}
COLORS=['#8b9aad','#d36728','#cc9f22','#006f75','#746097','#20354e']
def style(ax,axis='x'):
    ax.spines[['top','right','bottom','left']].set_visible(False)
    ax.grid(axis=axis,color='#e1e6e9')
    ax.tick_params(length=0,pad=4)
    ax.set_axisbelow(True)

def figures(raw):
    plt.rcParams.update({'font.size':10,'axes.titleweight':'bold','text.color':'#122e47','axes.labelcolor':'#122e47'})
    fig,axes=plt.subplots(2,2,figsize=(11.5,6.6),layout='constrained')
    for ax,s in zip(axes.flat,NAMES):
        w=48 if s=='digits' else 8
        data=raw.query('scenario==@s and width==@w')
        for i,k in enumerate(METHODS):
            v=100*data.loc[data.policy==k,'accuracy']
            if v.empty:
                continue
            ax.scatter(v,i+np.linspace(-.11,.11,len(v)),color=COLORS[i],alpha=.3,s=20)
            ax.errorbar(v.mean(),i,xerr=v.std(),capsize=3,color=COLORS[i],fmt='o',ms=6)
        ax.set_yticks(range(6),[v if s!='digits' or k!='cue' else '' for k,v in METHODS.items()])
        ax.set_title(NAMES[s],loc='left',pad=8)
        ax.invert_yaxis()
        if s!='digits': ax.set_xlim(65,88)
        ax.set_xlabel('Точность, %')
        style(ax)
    fig.suptitle('Кому достаются дополнительные шаги?   •   10 запусков, среднее ± SD',fontsize=15)
    fig.savefig(ROOT/'routing.png',dpi=180)
    plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
    subset=raw.query("width==8 and policy in ['gain_state','uncertainty']")
    for i,(s,method) in enumerate([(s,m) for s in ['equal','decoy','flipped'] for m in ['gain_state','uncertainty']]):
        d=subset.query("scenario==@s and policy==@method")
        for j,(col,title,c) in enumerate([('steps_signal','Есть сигнал','#006f75'),('steps_noise','Нет сигнала','#d36728')]):
            ax.barh(i+.35*j,d[col].mean(),.33,xerr=d[col].std(),color=c,label=title if i==0 else None)
    ax.set_yticks(np.arange(6)+.175,[NAMES[s]+'\n'+m for s in ['equal','decoy','flipped'] for m in ['Выигрыш','Неуверенность']],fontsize=9)
    ax.invert_yaxis()
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False)
    ax.set_xlabel('Среднее число шагов на пример')
    ax.set_title('Распределение шагов, ширина 8',loc='left')
    style(ax)
    for i,w in enumerate([8,24]):
        data=raw.query("scenario=='equal' and width==@w")
        t=data[data.policy.str.match('fixed_[0-8]$')].groupby('steps')
        bx.errorbar(t.linear_mac.mean(),100*t.accuracy.mean(),yerr=100*t.accuracy.std(),
                    fmt='o-',color=COLORS[3+2*i],ms=4,label=f'Ширина {w}, постоянная глубина')
        m=data[data.policy=='gain_state']
        bx.scatter(m.linear_mac.mean(),100*m.accuracy.mean(),marker='*',s=170,color=COLORS[3+2*i],edgecolor='white',zorder=4,label=f'Ширина {w}, контроллер')
    bx.set_xscale('log')
    bx.set_xlabel('Линейные MAC на пример, лог. шкала')
    bx.set_ylabel('Точность, %')
    bx.set_title('Цена вычислений, равная надёжность',loc='left')
    bx.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,frameon=False,fontsize=8)
    style(bx,'y')
    fig.savefig(ROOT/'cost.png',dpi=180)
    plt.close(fig)

if __name__=='__main__':
    data=pd.read_csv(ROOT/'results.csv')
    summarize(data)
    figures(data)
