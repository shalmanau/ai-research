"""Blind transfer chart from measured held-out aggregate tables."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
BASE=Path('results/classify')
def read(name):return list(csv.DictReader((BASE/name).open()))
def run():
    data={(r['task'],int(r['cut']),int(r['examples']),r['method']):r for r in read('noise_means.csv')}
    def y(cut,method,k=4,key='agreement'):return float(data['cifar100',cut,k,method][key])
    def num(x):return f'{x:.1f}'.replace('.',',')
    ink='#172e42';muted='#465f70';blue='#4063a1';teal='#087568';warm='#bc593a';gray='#77909d';paper='#f7f9fa'
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.labelcolor':ink,
                        'xtick.color':ink,'ytick.color':ink,'text.color':ink,'axes.titlecolor':ink})
    fig=plt.figure(figsize=(13.2,9.1),facecolor=paper)
    fig.text(.055,.949,'Какой шум помогает узнать оси обученной сети?',fontsize=22,weight='bold')
    fig.text(.055,.901,'Сеть обучена на CIFAR-10. Координаты карт CIFAR-100 выбираются по четырём примерам, следующий запрос отложен.',fontsize=11.2,color=muted)
    fig.text(.055,.840,'Согласие с исходной сетью на отложенном запросе, %',fontsize=15,weight='bold')
    labels=['Без коррекции','Сеть с другими весами','Белый спектр','Спектр 1/f','Реальная опора']
    options=['unadjusted','other','a0.0-c85','a1.0-c85','real']
    colors=[gray,gray,warm,teal,blue]
    for j,(cut,title) in enumerate(((4,'Первый MaxPool  ·  8 × 8 × 24'),(8,'Второй MaxPool  ·  4 × 4 × 48'))):
        x0=.214+.398*j
        ax=fig.add_axes([x0,.546,.355,.222],facecolor=paper)
        for i,key in enumerate(options):
            q=4-i;v=y(cut,key)
            lo,hi=(y(cut,key,key=h) for h in ('agreement_lo','agreement_hi'))
            ax.barh(q,v,color=colors[i],height=.63)
            ax.plot([lo,hi],[q,q],color=ink,lw=1.6)
            ax.plot([lo,hi],[q,q],'|',color=ink,ms=5)
            ax.text(hi+1.6,q,num(v),ha='left',va='center',weight='bold',fontsize=10,color=ink)
        ax.set_yticks(range(4,-1,-1),labels if j==0 else ['']*5)
        ax.set_xticks([0,25,50,75,100])
        ax.set_title(title,pad=9,weight='bold',fontsize=12,loc='left')
        ax.set_xlim(0,116);ax.set_ylim(-.6,4.6);ax.spines[:].set_visible(False)
        ax.xaxis.grid(True,color='#d6e0e5');ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    fig.text(.055,.460,'Что меняется при другом спектре',weight='bold',fontsize=14)
    fig.text(.561,.460,'Сколько нужно синтетических входов',weight='bold',fontsize=14)
    fig.text(.055,.426,'Первый MaxPool, точность всех осей и знаков, %',color=muted)
    fig.text(.561,.426,'Спектр 1/f, согласие ответа, %',color=muted)
    ax=fig.add_axes([.104,.176,.378,.186],facecolor=paper)
    matrix=np.asarray([[y(4,f'a{a:.1f}-c{c}',key='exact') for a in (0.,.5,1.,1.5,2.)] for c in (0,85,100)])
    cm=LinearSegmentedColormap.from_list('strength',['#f6d4bb','#eaf0ee','#a0d4c7','#0d6669'])
    ax.imshow(matrix,cmap=cm,vmin=0,vmax=100,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(5),['0','0,5','1','1,5','2']);ax.set_xlabel('Показатель степени α в амплитуде 1/fᵅ')
    ax.set_yticks(range(3),['0%','85%','100%'])
    ax.set_ylabel('Общий цвет')
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
    for i,rs in enumerate(matrix):
        for j,c in enumerate(rs):
            ax.text(j,i,num(c),va='center',ha='center',color='white' if c>=84 else ink,weight='bold')
    for u in (.5,1.5):ax.axhline(u,color=paper,lw=3)
    for u in (.5,1.5,2.5,3.5):ax.axvline(u,color=paper,lw=3)
    ax=fig.add_axes([.601,.176,.345,.198],facecolor=paper)
    sizes=[1,4,16,64,256,1024,4096]
    for cut,color,style in ((4,teal,'o'),(8,blue,'s')):
        a=[y(cut,'a1.0-c85' if n==4096 else f'n{n}') for n in sizes]
        ax.plot(range(7),a,marker=style,color=color,lw=2.,ms=5,label=('8 × 8' if cut==4 else '4 × 4'))
    ax.set_xticks(range(7),[str(n) for n in sizes]);ax.set_ylim(-3,106);ax.set_yticks([0,25,50,75,100])
    ax.set_xlabel('Число входов до смены осей')
    ax.yaxis.grid(True,color='#d6e0e5');ax.set_axisbelow(True)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=5)
    ax.legend(loc='lower right',ncol=2,frameon=False)
    fig.text(.055,.074,'588 групп, по два запуска сети в каждой. Верхние полосы показывают 95%-е интервалы при повторной выборке групп.',fontsize=10,color=muted)
    fig.text(.055,.049,'В основном сравнении 4 096 опорных входов, доля общего цвета 85%. Согласие измеряется без меток CIFAR-100.',fontsize=10,color=muted)
    for ext,dpi in [('png',180),('pdf',180),('preview.png',90)]:
        fig.savefig(BASE/f'noise.{ext}',dpi=dpi,facecolor=paper)
if __name__=='__main__':run()
