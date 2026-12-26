"""Mechanism check on four fresh reference draws, fixed two CNNs and target groups."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv
root=Path('results/classify')
with (root/'density_means.csv').open() as f:
    data={(int(r['pairs']),float(r['ridge']),int(r['examples'])):float(r['exact'])
          for r in csv.DictReader(f) if r['panel']=='additional'}
assert len(data)==300
ink='#172F43';mid='#466073';gray='#627584';blue='#165EAD';green='#00806B';orange='#BF5128'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'density-check',
 'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#3e5264','ytick.color':'#3e5264',
 'text.color':ink,'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14.8,8.7),dpi=140,facecolor='white')
fig.text(.039,.918,'Где дополнительные примеры ухудшают результат',fontsize=23,fontweight='bold')
fig.text(.040,.858,'Шаблон для скрытого слоя CNN оценён по парам 48-мерных векторов. Точность требует верного выбора всех осей и знаков.',color=mid,fontsize=13.1)
fig.text(.04,.785,'Меняем число пар с одной карты',fontweight='bold',fontsize=16.5)
fig.text(.53,.785,'Пересчитываем по числу пар',fontweight='bold',fontsize=16.5)
fig.text(.04,.745,'Локальный минимум смещается с 12 до 48 карт.',color=mid,fontsize=12.4)
fig.text(.53,.745,'Во всех трёх случаях минимум около 96 пар на ось.',color=mid,fontsize=12.4)
series=((8,blue,'o'),(4,orange,'s'),(2,green,'D'))
for side in range(2):
    ax=fig.add_axes([.09+.475*side,.267,.392,.43])
    ax.set_ylim(-1,103);ax.set_yticks(range(0,101,20))
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dce3e9',linewidth=.9)
    ax.set_xscale('log',base=2)
    if side==0:
        xx=[1,2,4,8,16,32,64,128,256]
        ax.set_xlim(.92,285);ax.set_ylabel('Правильные схемы, %',labelpad=12);ax.set_xlabel('Число опорных карт',labelpad=10)
        for h,c,_ in series:ax.axvline(96/h,lw=1,color=c,alpha=.4)
    else:
        xx=[12,24,48,96,192,384,768]
        ax.set_xlim(11,845);ax.set_xlabel('Число опорных пар на каждую ось',labelpad=10)
        ax.axvspan(86,107,color='#e7eef1',zorder=-2)
    ax.set_xticks(xx,list(map(str,xx)));ax.minorticks_off()
    for h,c,marker in series:
        for ridge in ((.001,.1) if side else (.001,)):
            k=sorted({n for m,r,n in data if m==h and r==ridge})
            x=[n*(h if side else 1) for n in k];y=[data[h,ridge,n] for n in k]
            ax.plot(x,y,marker=marker if ridge==.001 else None,ms=4.2,lw=2 if ridge==.001 else 1.8,
                    color=c,linestyle='-' if ridge==.001 else '--',alpha=1 if ridge==.001 else .81)
        midx=96//h
        if not side:
            height=data[h,.001,midx]
            ax.plot(midx,height,marker=marker,ms=7.6,mew=1.6,mfc='white',color=c)
            ax.text(midx,height-5,str(midx),ha='center',va='top',color=c,fontsize=12,fontweight='bold',
                    bbox=dict(boxstyle='round,pad=.15',facecolor='white',edgecolor='none'))
labels=[Line2D([0],[0],label=f'{h} '+('пар' if h==8 else 'пары')+' с карты',color=c,marker=m,ms=6.2,lw=2)
        for h,c,m in series]
fig.legend(handles=labels,ncol=3,loc='center',bbox_to_anchor=(.265,.145),frameon=False,fontsize=11.6,handlelength=1.6,columnspacing=1.4)
keys=[Line2D([0],[0],label='λ = 0,001',color=mid,lw=2),Line2D([0],[0],label='λ = 0,1',color=mid,lw=2,ls='--')]
fig.legend(handles=keys,ncol=2,loc='center',bbox_to_anchor=(.76,.145),frameon=False,fontsize=12)
fig.text(.040,.046,'Четыре новые выборки опорного шума, две обученные сети и 588 групп CIFAR-100. В каждой группе использованы четыре карты калибровки.',fontsize=11.3,color=mid)
for ext in ('svg','png','pdf'):fig.savefig(root/('density.'+ext),metadata={'Date':None} if ext=='svg' else {})
fig.savefig(root/'density_preview.png',dpi=78)
