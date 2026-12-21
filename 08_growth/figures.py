"""Replot stored tables without retraining."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, PURPLE, GRAY = '#007b76', '#c65422', '#5a4694', '#485b6c'
METHODS = {'bank':'Банк по ошибке', 'fresh':'Новые нейроны', 'random':'Случайный возврат',
           'inputs':'Только входы', 'fixed40':'Фикс. 40', 'fixed80':'Фикс. 80', 'fresh_free':'Новые, свой график', 'experts':'3 сети × 20', 'fixed20':'Фикс. 20'}
COLORS = {'bank':BLUE,'fresh':ORANGE,'random':PURPLE,'fixed40':GRAY, 'experts':'#348bc4'}
STREAMS = {'labels':'Повтор меток', 'unique':'Новые метки', 'pixels':'Смена пикселей', 'permuted':'Случайные метки'}


def style():
    plt.rcParams.update({'font.size':10, 'font.family':'DejaVu Sans',
                         'text.color':'#193044', 'axes.labelcolor':'#193044',
                         'xtick.color':'#425266', 'ytick.color':'#425266',
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#bec9d3', 'axes.axisbelow':True,
                         'axes.titleweight':'bold', 'axes.titlelocation':'left'})


def save(fig, filename):
    fig.savefig(HERE / filename, dpi=160, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot():
    style()
    edits, test, paired = [pd.read_csv(HERE / (stem + '.csv')) for stem in ('edits','test','paired')]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10,5.9), sharex=True, layout='constrained')
    main = edits.query("stream == 'labels' and method == 'bank'").groupby('step').mean(numeric_only=True)
    t = np.r_[main.index, 679]
    extend = lambda y: np.r_[y, y.iloc[-1]]
    for i, context in enumerate('ABACBCA'):
        for sub in (ax,bx):
            if i % 2:
                sub.axvspan(i*97, (i+1)*97, color='#e5eff5', alpha=.64, lw=0)
        ax.text((i+.5)*97, 45, context, ha='center', color=GRAY, weight='bold')
    ax.step(t, extend(main.width), where='post', lw=2, color=BLUE, label='В работе')
    ax.step(t, extend(main.stored), where='post', lw=2, color=PURPLE, label='В банке')
    ax.set(title='Как меняется ширина при смене имён классов', ylabel='Нейроны', ylim=(-2,51))
    ax.legend(loc='lower right', frameon=False, ncol=2)
    bx.bar(main.index, main.restored, width=6, color=PURPLE, label='Вернули')
    bx.bar(main.index, main['add']-main.restored, width=6, bottom=main.restored, color=BLUE, label='Создали')
    bx.bar(main.index, -main.cut, width=6, color=ORANGE, label='Убрали')
    bx.axhline(0, color=GRAY, lw=.8)
    bx.set(title='Операции на каждом шаге перестройки', xlabel='Шаг SGD с начала потока',
           ylabel='Нейроны', xlim=(-2,679), xticks=np.arange(0,680,97))
    bx.set_ylim(top=bx.get_ylim()[1]*1.3)
    bx.legend(loc='upper left', ncol=3, frameon=False)
    for sub in (ax,bx):
        sub.grid(axis='y', color='#d7e0e9', lw=.6)
    save(fig, 'structure.png')

    fig, axes = plt.subplots(1,4,figsize=(13.2,4.2),sharey=True,layout='constrained')
    selected = test[test.phase.isin((3,5,6,7)) & (test.j<=16)]
    for ax, (stream,label) in zip(axes, STREAMS.items()):
        for method,color in COLORS.items():
            subset = selected[(selected.stream==stream) & (selected.method==method)]
            acc = subset.groupby(['seed','j']).accuracy.mean().unstack()*100
            y = acc.mean()
            spread = stats.t.ppf(.975,len(acc)-1)*acc.sem()
            ax.fill_between(y.index,y-spread,y+spread,color=color,alpha=.12,lw=0)
            ax.plot(y.index,y,label=METHODS[method],color=color,lw=2)
        ax.grid(axis='y',color='#d7e0e9', lw=.65)
        ax.set(title=label,xlim=(1,16),ylim=(0,100),xlabel='Шаг после смены',xticks=[1,4,8,12,16])
    axes[0].set_ylabel('Тестовая точность, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center',ncols=5,frameon=False)
    save(fig, 'recovery.png')

    fig, axes = plt.subplots(1,4, figsize=(13.4,4.8),sharey=True,layout='constrained')
    ctrls = ['fresh','random','inputs','fresh_free','fixed40','fixed80','fixed20','experts']
    for ax,(stream,title) in zip(axes,STREAMS.items()):
        comp = paired[(paired.stream == stream)&(paired.metric=='early')].set_index('control').loc[ctrls]
        ax.axvline(0,color='#8698aa',lw=1,ls='--')
        ax.grid(axis='x',color='#d7e0e9',lw=.6)
        for k,r in enumerate(comp.itertuples()):
            col = BLUE if r.mean > 0 else ORANGE
            ax.errorbar(r.mean,-k,xerr=[[r.mean-r.low],[r.high-r.mean]],fmt='o',ms=6,color=col,capsize=4,lw=1.6)
            ax.annotate(f'{r.mean:+.1f}',(r.mean,-k),xytext=(0,7),textcoords='offset points',
                        ha='center',va='bottom',fontsize=8,color=col)
        ax.set(yticks=-np.arange(len(ctrls)),yticklabels=[METHODS[m] for m in ctrls],ylim=(-7.55,.65),
               xlabel='Банк минус контроль, п. п.', title=title)
        ax.margins(x=.16)
    save(fig, 'paired.png')


if __name__ == '__main__':
    plot()
