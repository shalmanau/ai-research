"""Pair signed radial contributions with the paired article estimates."""
from impulse_plot import *
D=ROOT/'signed'
def chart():
    w,q,Q,P=np.load(D/'muon/columns-8.npy').astype(float).T
    rank=np.argsort(-Q,kind='stable')[:5]
    best=rank[np.where(P[rank]>0)[0][0]]
    assert best==762
    fig=plt.figure(figsize=(14.5,8.0),facecolor='white')
    fig.text(.05,.926,'Один и тот же адрес при трёх вариантах ранней остановки',size=20,weight='bold')
    fig.text(.05,.863,'В Muon формула выбрала строку 3051 и столбец 762 во всех 32 группах по шесть одиночных токенов.',size=12,color=muted)
    fig.text(.05,.806,'Точное совпадение с известной правкой при восьми повторах объяснено ретроспективно. Для семи и девяти сделан прогноз.',size=10.4,color=muted)
    fig.text(.05,.714,'Какие столбцы направлены наружу',size=14,weight='bold')
    fig.text(.05,.664,'Пять лидеров по амплитуде Q при восьми повторах',size=10.2,color=muted)
    ax=fig.add_axes([.103,.274,.318,.355])
    ax.axvline(0,color=ink,linewidth=.8,zorder=1)
    ax.grid(axis='x',color=line,linewidth=.7,zorder=0)
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
    ax.set_xlim(-820,750);ax.set_ylim(-.5,4.5)
    ax.set_xticks([-600,-300,0,300,600],['−600','−300','0','300','600'])
    labels=[]
    for i,c in enumerate(rank):
        y=4-i;sign=np.sign(P[c])
        color=teal if c==best else blue if sign>0 else muted
        labels.append(str(c))
        ax.barh([y],[P[c]],color=color,height=.43,zorder=2)
        ax.text(P[c]+sign*25,y,format(P[c],'+.0f').replace('-','−'),ha='left' if sign>0 else 'right',
                color=color,va='center',weight='bold' if c==best else 'normal',size=10)
        fig.text(.452,.274+.355*(y+.5)/5,decimal(Q[c]),va='center',ha='center',color=color,size=10)
    ax.set_yticks(range(4,-1,-1),labels)
    for i,label in enumerate(ax.get_yticklabels()):
        if rank[i]==best:label.set_color(teal);label.set_weight('bold')
    fig.text(.452,.637,'Q',ha='center',size=9.6,weight='bold',color=muted)
    fig.text(.262,.19,'Средняя радиальная проекция P',size=10.3,ha='center',color=muted)
    fig.text(.54,.714,'Снижение KL к полным десяти повторам',size=14,weight='bold')
    fig.text(.54,.664,'За ноль принята остановка на той же глубине без правки',size=10.2,color=muted)
    ax=fig.add_axes([.588,.274,.363,.355])
    style(ax);ax.axhline(0,color=muted,lw=1.)
    ax.set_xticks(np.arange(3),['7 повторов','8 повторов','9 повторов'])
    ax.set_xlim(-.48,2.48);ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x)+'%'))
    cases=(('advance','Ранний старт первой позиции',blue,'s'),
           ('Q_last','Максимум Q без учёта знака',orange,'^'),
           ('outward','Максимум Q при P > 0',teal,'o'))
    table={(int(r['k']),r['method']):r for r in read(D/'scores.csv') if r['model']=='muon'}
    for k in (7,8,9):
        for i,(tag,label,color,marker) in enumerate(cases):
            row=table[k,tag]
            v,lo,hi=[100*float(row[name]) for name in ('fraction','lo','hi')]
            x=k-7+(i-1)*.19
            ax.plot([x,x],[0,v],color=color,lw=1.6,alpha=.4)
            ax.errorbar(x,v,yerr=[[v-lo],[hi-v]],fmt=marker,color=color,markersize=7,capsize=3,lw=1.3)
    markers=[Line2D([0],[0],color=c,marker=m,ls='none',markersize=7,label=s) for _,s,c,m in cases]
    fig.legend(handles=markers,loc='center',bbox_to_anchor=(.50,.126),frameon=False,ncol=3,fontsize=10.5)
    fig.text(.05,.055,'WikiText-2 train, 16 новых статей и 688 прогнозов. Интервалы 95% получены повторной выборкой статей. Оценка по полному словарю.',size=10.1,color=muted)
    render(fig,'signed')
if __name__=='__main__':chart()
