"""Build the plots only from verified tables."""
from impulse_audit import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator,LogLocator
ink='#102d42';muted='#4d6576';line='#d7e1e9'
orange='#bd4c23';blue='#175da9';teal='#087d74';violet='#683c86'
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'text.color':ink,'font.size':10,
                     'svg.hashsalt':'impulse','svg.fonttype':'none'})
def render(fig,name):
    for suffix in ('pdf','png','svg'):fig.savefig(ROOT/(name+'.'+suffix),dpi=160,facecolor='white')
    fig.savefig(ROOT/(name+'-preview.png'),dpi=82,facecolor='white')
    plt.close(fig)
def style(ax):
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color=line,linewidth=.7)
    ax.set_axisbelow(True)
def decimal(v):
    if abs(v)>99.9:return str(round(v)).replace('-','−')
    return ('%.3g'%v).replace('.',',').replace('-','−')
def main():
    readouts={(r['model'],r['split'],r['method']):r for r in read(ROOT/'means.csv')
              if r['left']=='4' and r['right']=='47'}
    specs=(('advance','Опережение первого токена',blue,'s'),('chosen','Один вес везде',orange,'o'),
           ('first','Вес только в начале',teal,'D'),('other','Вес на всех остальных позициях',violet,'^'))
    labels=['Muon   10 → 8','Lee   8 → 6','Lee   4 → 3']
    fig=plt.figure(figsize=(13.5,7.6))
    fig.text(.055,.923,'Как один вес меняет работу модели при ранней остановке',size=20,weight='bold')
    fig.text(.055,.864,'Снижение KL к исходной полной модели, в процентах от KL при обычной ранней остановке.',size=12,color=muted)
    fig.text(.055,.815,'Выше нуля — приближение к полному ответу. Ниже нуля — потеря качества.',size=11,color=muted)
    for k,(split,title,n) in enumerate((('wiki','WikiText-2',24),('noise','Случайные ID',16))):
        x0=.075+k*.47;ax=fig.add_axes([x0,.291,.395,.385])
        style(ax);ax.axhline(0,color='#6c889c',linewidth=1.2)
        ax.set_xticks(np.arange(3),labels,fontsize=10);ax.set_xlim(-.52,2.52)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x)+'%'))
        fig.text(x0,.724,title,weight='bold',size=15)
        for a,tag in enumerate(MODELS):
            with np.load(ROOT/tag/f'{split}.npz') as raw:
                means={label:y[:,:,0].mean(-1,dtype=float) for label,y in zip(raw['methods'].tolist(),raw['scores'])}
            w=np.random.default_rng(86455+n).multinomial(n,np.full(n,1/n),size=20000)/n
            den=means['ordinary'];ymax=0.
            for i,(name,_,color,mark) in enumerate(specs):
                g=den-means[name];v=100*g.mean()/den.mean()
                lo,hi=np.percentile(100*(w@g)/(w@den),[2.5,97.5])
                assert np.isclose(means[name].mean(),float(readouts[tag,split,name]['kl']))
                pos=a+(i-1.5)*.177
                ax.plot([pos,pos],[0,v],color=color,alpha=.3,lw=2)
                ax.errorbar(pos,v,yerr=[[v-lo],[hi-v]],fmt=mark,color=color,markersize=7,capsize=3,lw=1.4)
                ymax=max(ymax,hi)
                if name=='chosen':value=v
            ax.annotate(decimal(value)+'%',xy=(a,ymax),xytext=(0,12),textcoords='offset points',
                        color=orange,weight='bold',ha='center',fontsize=10)
        ax.margins(y=.25)
    handles=[Line2D([],[],color=c,marker=m,linestyle='',label=s,markersize=8) for _,s,c,m in specs]
    fig.legend(handles=handles,ncol=4,frameon=False,bbox_to_anchor=(.5,.165),loc='lower center',
               columnspacing=1.3,handletextpad=.4,fontsize=10)
    fig.text(.055,.112,'Для каждой сети один адрес выбран по шести отдельным ID без чтения выходного словаря.',size=10,color=muted)
    fig.text(.055,.064,'Интервалы 95% по 24 статьям или 16 случайным строкам. На каждую строку приходится 43 прогноза по полному словарю.',size=10,color=muted)
    render(fig,'impulse')
def aliases():
    metric={(r['anchor'],r['method']):r for r in read(ROOT/'equiv/values.csv')}
    info={key:json.loads((ROOT/'equiv'/key/'equivalence.json').read_text()) for key in ('auto','pilot')}
    fig=plt.figure(figsize=(13.5,7.5))
    fig.text(.055,.922,'Можно ли перенести действие одного веса на другой адрес',size=20,weight='bold')
    fig.text(.055,.861,'Расхождение сообщений V с выбранной заменой за восемь повторов. Меньше — ближе к цели.',size=12,color=muted)
    fig.text(.055,.815,'Единица соответствует исходной сети. Шкала логарифмическая. Каждая точка — один адрес.',size=11,color=muted)
    lo,hi=100,0
    axes=[]
    for i,tag in enumerate(('auto','pilot')):
        c=info[tag]['op']['col'];q=info[tag]['passed']
        x0=.080+i*.47;ax=fig.add_axes([x0,.293,.386,.385]);axes.append(ax)
        style(ax);ax.axhline(1.,color='#506c81',linewidth=1.2,ls='--')
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:decimal(x)))
        ax.set_xticks(np.arange(4),['Расчёт','Обычный\nпроход','Копия\nизменения','Перестановка'],fontsize=10)
        ax.set_xlim(-.55,3.55)
        fig.text(x0,.726,f'Столбец {c}  ·  {q} подходящих замен',fontsize=14,weight='bold')
        rows=read(ROOT/'equiv'/tag/'details.csv')
        for j,(case,col) in enumerate((('analytic',teal),('clean',blue),('copied',orange),('permuted',violet))):
            y=np.array([float(r['D']) for r in rows if r['method']==case])
            med=float(metric[tag,case]['median'])
            assert np.isclose(np.median(y),med) and y.min()>0
            offsets=np.random.default_rng(7001+j).permutation(np.linspace(-.19,.19,len(y)))
            ax.scatter(j+offsets,y,s=31,facecolors=col,edgecolors='white',linewidth=.4,alpha=.76)
            ax.plot([j-.28,j+.28],[med,med],lw=2.2,color=col)
            lo=min(lo,y.min());hi=max(hi,y.max())
    for ax in axes:ax.set_ylim(lo/2,hi*2)
    fig.text(.055,.146,'Отрезок — медиана по 16 столбцам. Расчёт использует изменённую траекторию. Обычный проход использует исходную.',size=10,color=muted)
    fig.text(.055,.098,'Коэффициенты определены по 6 одиночным ID. Все проверки проведены на 24 новых ID без других токенов в контексте.',size=10,color=muted)
    fig.text(.055,.050,'Число подходящих замен указано по локальному критерию. Реальные траектории всех этих замен по отдельности не оценивались.',size=10,color=muted)
    render(fig,'aliases')
if __name__=='__main__':
    if '--aliases' not in sys.argv:main()
    if '--main' not in sys.argv:aliases()

