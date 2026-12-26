"""Fixed protocol in two modalities, using independent test clusters."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv
root=Path('results/classify')
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
data={}
for r in read('noise_means.csv'):
    if r['cut']=='4' and r['examples']=='4':
        key={'a0.0-c85':'white','a1.0-c85':'pink'}.get(r['method'],r['method'])
        data[r['task'],key]=r
for r in read('sound_means.csv'):
    if r['cut']=='4' and r['examples']=='4':data['speech',r['method']]=r
ink='#172F43';mid='#466073';gray='#627584';blue='#165EAD';green='#00806B';orange='#BF5128'
plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'speech-check',
 'axes.edgecolor':'#c6d1d9','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#3e5264','ytick.color':'#3e5264',
 'text.color':ink,'axes.labelcolor':'#3e5264','font.size':12,'axes.linewidth':1,'xtick.major.size':0,'ytick.major.size':0})
fig=plt.figure(figsize=(14.8,8.7),dpi=140,facecolor='white')
fig.text(.038,.925,'Как шум помогает согласовать две части одной сети',fontsize=23,fontweight='bold')
fig.text(.039,.868,'Порядок и направления пространственных или временных осей изменены. Для калибровки доступны четыре карты без меток.',color=mid,fontsize=13.1)
fig.text(.039,.78,'Согласие с исходной сетью',fontweight='bold',fontsize=16.5)
fig.text(.554,.78,'Точность распознавания речи',fontweight='bold',fontsize=16.5)
fig.text(.039,.735,'Доля сохранённых ответов на новых входах, %',color=mid,fontsize=12.7)
fig.text(.554,.735,'Доля верных классов на 1823 командах, %',color=mid,fontsize=12.7)
def setup(ax,left,ticks):
    ax.set_xlim(left,110);ax.set_xticks(ticks);ax.set_axisbelow(True)
    ax.xaxis.grid(True,lw=.9,color='#dae3e9');ax.tick_params(pad=6)
def point(ax,c,t,k,y,name):
    r=data[t,k];p=float(r[name]);a=float(r[name+'_lo']);b=float(r[name+'_hi'])
    ax.plot([a,b],[y,y],color=c,lw=2.1,solid_capstyle='round')
    ax.plot([a,b],[y,y],linestyle='none',marker='|',color=c,ms=8.5,mew=1.3)
    ax.plot(p,y,marker='o',ms=6.2,color=c)
    ax.text(max(b+.9,p+2),y,f'{p:.2f}'.replace('.',','),va='center',color=c,fontsize=10.6,
            fontweight='bold' if k=='pink' else 'normal')
ax=fig.add_axes([.144,.25,.355,.44])
setup(ax,10,[20,40,60,80,100])
ax.set_ylim(-.54,2.54);ax.set_yticks([2,1,0],['CIFAR-10','CIFAR-100','Речь'])
groups=(('unadjusted','Без калибровки',gray),('white','Белый спектр',orange),
        ('pink','Спектр 1/f',green),('real','Реальные данные',blue))
for j,t in enumerate(('cifar','cifar100','speech')):
    if j%2==0:ax.axhspan(2-j-.47,2-j+.47,color='#f2f6f8',zorder=-2)
    for i,(k,label,c) in enumerate(groups):
        point(ax,c,t,k,2-j+.195*(1.5-i),'agreement')
leg=[Line2D([0],[0],label=l,color=c,marker='o',ms=6.2,lw=1.8) for k,l,c in groups]
fig.legend(handles=leg,ncol=2,bbox_to_anchor=(.265,.15),loc='center',frameon=False,fontsize=12.2)
ax=fig.add_axes([.70,.20,.267,.49]);setup(ax,47,[50,60,70,80,90,100])
items=[('unadjusted','Без калибровки',gray),('white','Белый спектр',orange),
       ('frequency','Только частота',mid),('time','Только время',mid),
       ('red','Спектр 1/f²',mid),('pink','Спектр 1/f',green),
       ('real','Реальные данные',blue),('original','Исходная сеть',ink)]
ax.set_ylim(-.7,7.7)
ax.set_yticks(range(8),[v[1] for v in items[::-1]])
for i,(k,label,c) in enumerate(items):
    if k=='pink':ax.axhspan(7-i-.46,7-i+.46,color='#e6f4f0',zorder=-2)
    point(ax,c,'speech',k,7-i,'accuracy')
fig.text(.557,.135,'Спектр 1/f против белого',fontsize=12.3,color=mid)
with (root/'sound_primary.csv').open() as f:z=next(csv.DictReader(f))
fmt=lambda k:f'{float(z[k]):.2f}'.replace('.',',')
fig.text(.965,.135,'+'+fmt('accuracy')+' п. п.  ['+fmt('accuracy_lo')+', '+fmt('accuracy_hi')+']',ha='right',fontweight='bold',fontsize=12.2,color=green)
fig.text(.039,.049,'Две сети на каждом типе данных. Шаблоны рассчитаны на 4096 входах. Интервалы 95% по 588 группам изображений или 38 группам речи.',fontsize=11.4,color=mid)
for ext in ('svg','png','pdf'):fig.savefig(root/('sound.'+ext),metadata={'Date':None} if ext=='svg' else {})
fig.savefig(root/'sound_preview.png',dpi=78)
