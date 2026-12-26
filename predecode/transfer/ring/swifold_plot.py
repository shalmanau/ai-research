"""Show all three validation-selected families against both strong controls."""
from pathlib import Path
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
root=Path('results/ring/swifold')
with (root/'effects.csv').open() as f:
    data={(r['split'],int(r['k']),r['left'],r['right']):r for r in csv.DictReader(f)
          if r['start']=='4' and r['end']=='127'}
ink='#142c40';muted='#465f73';blue='#1764b0';orange='#cb5a2a';green='#00806b'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'swifold',
 'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#3e5264','ytick.color':'#3e5264','text.color':ink,
 'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14,9.3),dpi=140,facecolor='white')
fig.text(.04,.935,'Что даёт коррекция внутри повторяемого блока',fontsize=22.8,fontweight='bold')
fig.text(.041,.882,'Снижение NLL относительно двух методов той же глубины, в натах на токен. Положительные значения лучше.',fontsize=13.2,color=muted)
for x,name in ((.04,'WikiText-2'),(.545,'AG News')):
    fig.text(x,.816,name,fontsize=16,fontweight='bold')
methods=[('projection','Проекция MLP',orange,'o'),('compact','Поканальная поправка',blue,'s'),
         ('branches','Четыре ветви',green,'D')]
k=[5,6,7,8]
for i,(control,title) in enumerate((('hstart','К продвижению одной позиции'),('reference','К лучшему контрольному методу на validation'))):
    for j,phase in enumerate(('test_extra','news_extra')):
        ax=fig.add_axes([.09+.485*j,.563-.33*i,.392,.198])
        ax.set_title(title,loc='left',pad=8,fontsize=12,color=muted)
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dce3e9',linewidth=.9)
        ax.tick_params(pad=6)
        ax.axhline(0,color='#68859a',lw=1.3,zorder=1)
        ax.set_xlim(4.5,8.5);ax.set_xticks(k)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
        for p,(name,label,color,marker) in enumerate(methods):
            a=np.array([[float(data[phase,b,name,control]['nll_'+z]) for z in ('gain','lo8','hi8')] for b in k])
            line,lo,hi=a.T
            xx=np.asarray(k)+.18*(p-1)
            ax.errorbar(xx,line,yerr=np.stack([line-lo,hi-line]),fmt=marker,color=color,
                        lw=0,elinewidth=1.5,capsize=3,mew=1,markersize=6.3)
        if i==1:ax.set_xlabel('Число повторов',labelpad=9,fontsize=11.6)
handles=[Line2D([0],[0],color=c,marker=m,lw=0,markersize=7,label=label) for _,label,c,m in methods]
fig.legend(handles=handles,ncol=3,loc='center',bbox_to_anchor=(.5,.128),frameon=False,fontsize=13)
fig.text(.041,.072,'В каждой группе вариантов настройка выбрана на шести отдельных отрезках WikiText-2. Тестовые корпуса в выборе не участвовали.',color=muted,fontsize=11.2)
fig.text(.041,.037,'Модель 455М. В каждом корпусе 48 групп документов по 123 прогноза. Парные интервалы с поправкой на восемь проверок.',color=muted,fontsize=11.2)
for ext in ('svg','png','pdf'):fig.savefig(root/('swifold.'+ext),metadata={'Date':None} if ext=='svg' else {})
fig.savefig(root/'preview.png',dpi=80)
