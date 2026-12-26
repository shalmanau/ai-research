"""A coordinate chart transformed by the real measured CIFAR-100 layout. No photographs."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from spatial import OUT,address,symmetries

def read(name):return list(csv.DictReader((OUT/name).open()))
def chart():
    with np.load(OUT/'spatial-cifar100-pixel.npz') as z:
        p=z['permutations'][0].astype(int)
        c=z['signs'][0].astype(int)
        out=z['learned'][0,2].astype(int)
    received=address(p,c[p]);estimate=address(out[2:12],out[12:22]);found=received[estimate]
    assert out[1]==8 and np.any((found==symmetries(5)).all(1))
    u,v=np.meshgrid(np.linspace(0,1,32),np.linspace(0,1,32))
    rgb=(np.stack([.08+.82*u,.16+.6*(1-v)+.09*(1-u),.15+.66*(1-u)*(.55+.45*v)],-1))
    rgb[::8]*=.86;rgb[:,::8]*=.86
    rgb=rgb.reshape(-1,3)
    return [rgb[i].reshape(32,32,3) for i in [np.arange(1024),received,found]]

def heat():
    data=read('spatial.csv');bounds=read('boundary.csv')
    rows=[];names=[]
    for key,label in (('cifar100','CIFAR-100'),('cifar','CIFAR-10'),('svhn','SVHN')):
        x=[float(r['strict']) for r in data if r['task']==key and r['mode']=='pixel']
        rows.append(x);names.append(label)
    for key,label,mode in [('fashion','Fashion-MNIST, открытый край','open'),('fashion','Fashion-MNIST, нулевая рамка','zero'),
                           ('mnist','MNIST, нулевая рамка','zero'),('cifar-frame','CIFAR-10, добавлена рамка','zero')]:
        x=[float(r['strict_pct']) for r in bounds if r['task']==key and r['mode']=='pixel' and r['energy']==mode]
        rows.append(x);names.append(label)
    return np.array(rows),names
def render():
    ink='#142b40';ghost='#485e70';paper='#f7f9fa'
    plt.rcParams.update({'font.size':11,'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                        'axes.titleweight':'semibold','axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink})
    fig=plt.figure(figsize=(12.2,9.2),facecolor=paper)
    fig.text(.055,.949,'Какие координаты лежат рядом?',fontsize=25,weight='bold',va='center')
    fig.text(.055,.903,'На сетке 32 × 32 поиск сравнивает 12 585 состояний. У каждого минимума есть восемь симметрий.',fontsize=12,color=ghost)
    for j,(img,label) in enumerate(zip(chart(),('Исходные координаты','После смены осей','После выбора сетки'))):
        ax=fig.add_axes([.055+.298*j,.605,.277,.239]);ax.axis('off');ax.imshow(img,interpolation='nearest')
        ax.set_title(label,pad=8,fontsize=12)
    fig.text(.055,.569,'Цвет кодирует исходные координаты. Применён маршрут, измеренный в первой группе CIFAR-100.',color=ghost)
    fig.text(.055,.507,'Доля групп с единственной верной геометрией, %',fontsize=17,weight='bold')
    arr,labels=heat()
    ax=fig.add_axes([.375,.128,.558,.31])
    cmap=LinearSegmentedColormap.from_list('confidence',['#f6d4bb','#eaf0ee','#a0d4c7','#0d6669'])
    ax.imshow(arr,cmap=cmap,vmin=0,vmax=100,aspect='auto',interpolation='nearest')
    ax.set_xticks(np.arange(3),['1 пример','4 примера','16 примеров'],weight='bold')
    ax.set_yticks(np.arange(len(arr)),labels);ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=9)
    for w in ax.spines.values():w.set_visible(False)
    for h in np.arange(.5,len(arr)-.5):ax.axhline(h,color=paper,lw=2 if h!=2.5 else 5)
    for p in (.5,1.5):ax.axvline(p,color=paper,lw=3)
    for i,r in enumerate(arr):
        for j,c in enumerate(r):
            s=str(int(c)) if c in (0.,100.) else f'{c:.2f}'.replace('.',',')
            ax.text(j,i,s,ha='center',va='center',fontsize=12,weight='bold',color='white' if c>=84 else ink)
    fig.text(.055,.074,'Успех означает ровно восемь решений, связанных отражениями и поворотами правильной сетки.',fontsize=10,color=ghost)
    fig.text(.055,.049,'В SVHN 1 531 непересекающаяся группа, в остальных наборах по 588. Метрическая шкала относится к геометрии сетки.',fontsize=10,color=ghost)
    fig.savefig(OUT/'spatial.png',dpi=180,facecolor=paper)
    fig.savefig(OUT/'spatial.pdf',facecolor=paper)
    fig.savefig(OUT/'spatial-preview.png',dpi=90,facecolor=paper)
if __name__=='__main__':render()
