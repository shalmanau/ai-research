"""Common-position comparisons on held-out document groups, with paired bootstrap intervals."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
import json,csv,sys
import numpy as np
root=Path('results/ring/prefix')
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/prefix')
manifest=json.loads((source/'manifest.json').read_text())
ink='#142c40';muted='#465f73';blue='#1764b0';orange='#cb5a2a';green='#00806b'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'prefix-promotion',
 'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'xtick.color':'#3e5264','ytick.color':'#3e5264','text.color':ink,
 'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14,9.3),dpi=140,facecolor='white')
fig.text(.04,.935,'Сколько токенов нужно продвинуть вперёд',fontsize=23,fontweight='bold')
fig.text(.041,.882,'Снижение потери относительно ранней остановки той же глубины, в натах на токен. Выше — лучше.',fontsize=13.7,color=muted)
for x,name in ((.04,'WikiText-2'),(.545,'AG News')):
    fig.text(x,.816,name,fontsize=16,fontweight='bold')
rng=np.random.default_rng(108604)
choices=[('p0','0'),('p1','1'),('p2','2'),('p4','4'),('p8','8'),('p16','16'),('p32','32'),('late','Все'),('rest','Без 0')]
styles=[(7,orange,'o'),(8,blue,'s'),(9,green,'D')]
coordinates=np.array([0,1,2,3,4,5,6,7.6,8.85])
for j,phase in enumerate(('test_extra','news_extra')):
    with np.load(source/(phase+'.npz')) as file:arr={k:file[k].astype(float)[:,32:,2:].mean(1) for k in file.files}
    assert len(arr['10_teacher'])==48
    w=rng.multinomial(48,np.full(48,1/48),size=20000)/48
    for i,axis in enumerate(('Снижение NLL','Снижение KL')):
        ax=fig.add_axes([.09+.485*j,.555-.312*i,.391,.226])
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dce3e9',linewidth=.9)
        ax.tick_params(pad=6)
        ax.axvspan(6.76,9.55,color='#f2f5f8',zorder=-2)
        ax.axhline(0,color='#9aacbb',lw=1.1,zorder=1)
        ax.set_xlim(-.35,9.55)
        ax.set_xticks(coordinates,[c[1] for c in choices])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('.',',')))
        ax.set_ylabel(axis,labelpad=9,fontsize=11.2)
        for k,color,marker in styles:
            delta=np.stack([arr[f'{k}_p0'][:,i]-arr[f'{k}_{name}'][:,i] for name,_ in choices],1)
            lo,hi=np.percentile(w@delta,[2.5,97.5],axis=0)
            line=delta.mean(0)
            q=coordinates+.087*(k-8)
            ax.plot(q[:7],line[:7],marker=marker,color=color,ms=5.1,lw=2.2)
            ax.errorbar(q,line,yerr=np.stack([line-lo,hi-line]),fmt=marker,color=color,
                        lw=0,elinewidth=1.25,capsize=2.7,mew=1,markersize=5.1)
        if i==1:ax.set_xlabel('Число первых токенов с полным расчётом',labelpad=9,fontsize=11.3)
handles=[Line2D([0],[0],color=c,marker=m,lw=2.2,markersize=6.5,label=f'{k} повторов') for k,c,m in styles]
fig.legend(handles=handles,ncol=3,loc='center',bbox_to_anchor=(.5,.137),frameon=False,fontsize=13)
fig.text(.041,.082,'«Все» использует полные ключи и значения каждого предшествующего токена. «Без 0» возвращает первому токену раннюю версию.',color=muted,fontsize=11.3)
fig.text(.041,.047,'455 млн параметров. В каждом корпусе 48 раздельных групп документов, по 95 прогнозов. Показаны парные 95%-е интервалы.',color=muted,fontsize=11.3)
for ext in ('svg','png'):fig.savefig(root/('prefix.'+ext),metadata={'Date':None} if ext=='svg' else {})
fig.savefig(root/'prefix.pdf')
fig.savefig(root/'preview.png',dpi=80)
