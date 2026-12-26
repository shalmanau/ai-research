"""Plot the measured curve and the single-vector extrapolation."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[var]='1'
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import csv
root=Path('results/ring')
def read(path):
    with path.open() as f:return list(csv.DictReader(f))

plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'byte-loop-depth',
 'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'xtick.color':'#3e5264','ytick.color':'#3e5264','text.color':'#152b3e',
 'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14,7.8),dpi=140,facecolor='white')
ink='#152b3e';muted='#465f73';blue='#1764b0';orange='#cb5a2a';green='#00806b';purple='#7651b5'
data=read(root/'offset_means.csv')
axes=[fig.add_axes([.076,.277,.376,.45]),fig.add_axes([.566,.277,.376,.45])]
fig.text(.042,.925,'Как меняется точность при повторении одного блока',fontsize=23,fontweight='bold',color=ink)
fig.text(.043,.865,'Обучение на шести шагах. Каждый следующий шаг удваивает доступный контекст.',fontsize=14,color=muted)
depths=np.arange(3,9)
for ax,split,desc,start in zip(axes,('pg','wiki'),('Книги PG-19','WikiText-2'),(.043,.535)):
    fig.text(start,.795,desc,fontsize=16,fontweight='bold')
    rows={(int(r['depth']),r['method']):float(r['acc']) for r in data if r['mode']=='tied' and r['split']==split}
    base=rows[4,'teacher']
    ax.axvspan(5.83,6.17,color='#edf1f4',zorder=-2)
    ax.grid(axis='y',color='#dce3e9',linewidth=.9)
    ax.tick_params(pad=7)
    ax.set_axisbelow(True)
    ax.set_xticks(depths,[f'{d}\n±{1<<(int(d)-1)}' for d in depths])
    ax.set_xlim(2.75,8.25)
    all_scores=[]
    for mode,color,marker,style,lw in [('raw',orange,'o','-',2.8),('linear_from_d4',purple,'s','--',2.4),('mean',green,'o','-',2.7)]:
        def score(d):
            if d==6:return base
            if mode=='linear_from_d4' and d==4:return rows[d,'mean']
            return rows[d,mode]
        y=[score(d) for d in depths]
        all_scores.extend(y)
        ax.plot(depths,y,marker=marker,color=color,ms=6.6,lw=lw,ls=style)
    ax.scatter([6],[base],color=ink,s=49,zorder=4)
    ax.annotate(f'{base:.2f}%'.replace('.',','),(6,base),xytext=(0,12),textcoords='offset points',
                va='baseline',ha='center',color=ink,fontweight='bold')
    lo=2*np.floor((min(all_scores)-.7)/2);hi=2*np.ceil((max(all_scores)+2.5)/2)
    ax.set_ylim(lo,hi)
    step=4 if hi-lo>15 else 3
    ticks=np.arange(lo,hi,step)
    ax.set_yticks(ticks,[f'{int(a)}%' for a in ticks])
    ax.set_xlabel('Число шагов и радиус контекста в байтах',labelpad=9,fontsize=11.2)
handles=[Line2D([0],[0],color=c,linestyle=style,marker=m,lw=2.7,markersize=7,label=label) for c,style,m,label in (
  (orange,'-','o','Без поправки'),(green,'-','o','Поправка для каждой глубины'),
  (purple,'--','s','Один вектор с глубины 4 для всех глубин'))]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.112),ncol=3,frameon=False,fontsize=12,handlelength=2.8)
fig.text(.043,.038,'По 81 920 целей на корпус, три инициализации. Поправки рассчитаны на пяти других книгах без целевых меток.',fontsize=11.4,color=muted)
for ext in ('svg','png'):
    fig.savefig(root/('depth_offset.'+ext),metadata={'Date':None} if ext=='svg' else {})
