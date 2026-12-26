"""Plot relative KL on the independent articles, including all preselected candidates."""
from impulse_plot import *
D=ROOT/'equiv'
def create():
    metrics={(r['anchor'],r['method']):r for r in read(D/'texts.csv')}
    fig=plt.figure(figsize=(13.8,8.35),facecolor='white')
    fig.text(.046,.93,'Разные веса воспроизводят одну и ту же правку',size=22,weight='bold')
    fig.text(.047,.869,'Меняется один вес в строке 3051. Новые адреса и значения рассчитаны по шести отдельным токенам.',size=12,color=muted)
    fig.text(.047,.822,'По горизонтали — KL к выбранной правке в процентах от KL без вмешательства. Чем левее, тем точнее перенос.',size=11,color=muted)
    ax=fig.add_axes([.327,.238,.522,.49])
    ax.set_xscale('log');ax.set_xlim(.085,520);ax.set_ylim(-.7,8.9)
    ax.set_xticks([.1,.3,1,3,10,30,100,300])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x)+'%'))
    ax.set_yticks([]);ax.grid(axis='x',color=line,lw=.7)
    ax.tick_params(which='both',length=0,pad=7)
    ax.axvline(100.,ls=(0,(4,4)),color=muted,lw=1.1)
    ax.axhline(4.1,color=line,lw=.9)
    ax.set_axisbelow(True)
    fig.text(.046,.754,'Исходная правка',weight='bold',size=10,color=muted)
    fig.text(.205,.754,'Столбец и вес',weight='bold',size=10,color=muted)
    fig.text(.904,.754,'Остаток',weight='bold',size=10,color=muted,ha='center')
    def axis(y):return .238+.49*(y+.7)/9.6
    def number(x):
        return ('%g'%float(x)).replace('.',',').replace('-','−')
    for idx,tag in enumerate(('auto','pilot')):
        b=8.1-idx*5.
        base=json.loads((D/tag/'equivalence.json').read_text())['op']
        fig.text(.046,axis(b-.35),'Столбец '+str(base['col']),fontsize=12,weight='bold',va='center')
        fig.text(.046,axis(b-1.10),'Вес '+number(base['after']),fontsize=11,color=muted,va='center')
        cases=[r for r in read(D/tag/'details.csv') if r['method']=='analytic' and int(r['index'])<4]
        for j,r in enumerate(cases):
            y=b-j
            fig.text(.205,axis(y),f"{r['col']}  →  {number(r['after'])}",fontsize=11,va='center')
            data=[metrics[tag,tag+'-'+name+'-'+str(j)] for name in ('analytic','permuted')]
            x0,x1=[100*float(z['D']) for z in data]
            ax.plot([x0,x1],[y,y],color='#c1cdd7',lw=1,alpha=.9)
            for k,(style,color,z) in enumerate(zip(('o','s'),(teal,orange),data)):
                a,l,u=[100*float(z[p]) for p in ('D','lo','hi')]
                ax.errorbar(a,y+.08*(1-2*k),xerr=[[a-l],[u-a]],color=color,fmt=style,capsize=3,
                            mfc=color,mec='white',mew=.7,markersize=7.6,elinewidth=1.5)
            fig.text(.904,axis(y),('%.2f'%x0).replace('.',',')+'%',ha='center',va='center',color=teal,weight='bold',size=11)
    handles=[Line2D([],[],ls='',marker='o',ms=8,color=teal,label='Амплитуда рассчитана по активациям'),
             Line2D([],[],ls='',marker='s',ms=8,color=orange,label='Амплитуды перемешаны'),
             Line2D([],[],ls='--',color=muted,lw=1.1,label='Без правки')]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.5,.117),frameon=False,fontsize=11)
    fig.text(.047,.087,'LoopLM Muon, восемь повторов. В каждом опыте исходный вес оставлен без изменения, правка внесена в другой столбец.',size=10,color=muted)
    fig.text(.047,.046,'12 новых статей WikiText-2, 516 прогнозов. Интервалы 95% по статьям. Шкала логарифмическая. KL измерена по полному словарю.',size=10,color=muted)
    render(fig,'aliases-text')
if __name__=='__main__':create()

