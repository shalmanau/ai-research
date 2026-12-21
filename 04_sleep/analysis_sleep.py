"""Reproduce the contrasts and plots from archived CSVs, without training."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LABELS = {'no_sleep': 'Без сна', 'local': 'Сон в группе', 'global': 'Сон среди 10',
          'offset': 'Сдвиг по снам', 'noise': 'Исходный шум',
          'shuffled': 'Перестановка', 'real': 'Реальные цифры',
          'joint': 'Совместно', 'after_A': 'Сразу после A'}
METRICS = ['balanced', 'A', 'B', 'within_A', 'within_B', 'calibrated']
COL = {'no_sleep': '#495568', 'local': '#00756E', 'global': '#C56422',
       'offset': '#6844AA', 'noise': '#2168AC', 'shuffled': '#B63653', 'real': '#51743B'}


def summaries(df, probes):
    main = df.groupby(['dose', 'method'])[METRICS].mean() * 100
    main.to_csv(ROOT / 'summary.csv')
    check = probes.groupby(['dose', 'kind'])[['probe_A', 'probe_B']].mean() * 100
    check.to_csv(ROOT / 'probe_summary.csv')
    contrasts = []
    rng = np.random.default_rng(349)
    n = df.split.nunique()
    sampled = rng.integers(0, n, size=(10000, n))
    for dose in (1, 6, 24):
        at = df[df.dose == dose]
        assert at.groupby(['split', 'method']).size().eq(4).all()
        pair = at.groupby(['split', 'method'])[METRICS].mean().unstack()
        for metric in METRICS:
            for ref in ('no_sleep', 'global', 'shuffled', 'noise', 'offset', 'real'):
                d = 100 * (pair[(metric,'local')] - pair[(metric,ref)]).to_numpy()
                lo, hi = np.quantile(d[sampled].mean(axis=1), [.025, .975])
                contrasts.append(dict(dose=dose, metric=metric, reference=ref, delta=d.mean(),
                                      low=lo, high=hi, wins=int((d > 0).sum()), splits=n))
    diff = pd.DataFrame(contrasts)
    diff.to_csv(ROOT / 'contrasts.csv', index=False)
    return main, check, diff


def plot(df, main, check, samples):
    plt.rcParams.update({'font.family': 'DejaVu Sans','font.size': 10.5, 'axes.titleweight':'bold',
                        'text.color':'#203753','axes.labelcolor':'#203753',
                        'xtick.color':'#203753','ytick.color':'#203753',
                        'axes.spines.right':False,'axes.spines.top':False, 'axes.edgecolor':'#A0B1BA',
                        'axes.axisbelow':True})
    doses = [1,6,24]
    x = np.arange(3)
    fig, axes = plt.subplots(1,3,figsize=(13,4.8))
    for ax, metric, title in zip(axes,('balanced','within_A','calibrated'),
                                ('Выбор среди 10 цифр','Выбор внутри A','С калибровкой по данным')):
        for name in ('no_sleep','global','local','noise','real'):
            y = main.xs(name, level='method')[metric].loc[doses].to_numpy()
            ax.plot(x, y, marker='o',label=LABELS[name],lw=2.8 if name == 'local' else 1.8,
                    color=COL[name], ls='--' if name == 'real' else '-')
        ax.set(ylim=(0,102), xticks=x, xticklabels=doses, xlabel='Эпохи на B', title=title)
        ax.grid(axis='y', color='#E4EBEF')
    axes[0].set_ylabel('Точность, %')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False)
    fig.suptitle('Когда помогает групповой сон?',fontweight='bold',size=16)
    fig.tight_layout(rect=(0,.08,1,.97))
    fig.savefig(ROOT/'time.png',dpi=155,bbox_inches='tight')
    plt.close(fig)

    at = df[df.dose==6].groupby(['split','method'])[METRICS].mean().unstack()
    fig, axes = plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={'width_ratios':[1.15,1]})
    ax=axes[0]
    methods = ('real','local','global','offset','shuffled','noise','no_sleep')
    y = np.arange(len(methods))
    for i, method in enumerate(methods):
        v = main.loc[(6,method)]
        ax.plot([v.A, v.B], [i,i], color='#B2C1CC', lw=2)
        ax.scatter(v.A,i,color='#00756E', s=65,label='Старые A' if not i else None)
        ax.scatter(v.B,i,color='#C56422', marker='D', s=60,label='Новые B' if not i else None)
    ax.set(yticks=y,yticklabels=[LABELS[k] for k in methods],xlim=(-3,103),
           xlabel='Верные ответы среди 10 цифр, %',title='Какая группа выигрывает?')
    ax.grid(axis='x', color='#E4EBEF')
    ax.legend(loc='lower center',bbox_to_anchor=(0.5,-.32),ncol=2,frameon=False)
    ax=axes[1]
    for j,key in enumerate(('balanced','within_A','calibrated')):
        d=(at[(key,'local')]-at[(key,'no_sleep')]).to_numpy()*100
        x=j+np.linspace(-.14,.14,len(d))
        ax.scatter(x,d,c='#00756E',s=30,alpha=.72)
        ax.plot([j-.24,j+.24],[d.mean()]*2, color='#223056',lw=3)
    ax.axhline(0,color='#8693A5',lw=1,ls='--')
    ax.grid(axis='y', color='#E4EBEF')
    ax.set(xticks=range(3),xticklabels=['Среди 10','Внутри A','С калибровкой'],
           ylabel='Групповой сон минус отсутствие сна, п.п.',title='Прирост по разбиениям')
    ax.text(.5,-.20,'Точка — разбиение, черта — среднее',ha='center',transform=ax.transAxes)
    fig.suptitle('После шести эпох на новых цифрах',fontweight='bold',size=16)
    fig.tight_layout(rect=(0,.02,1,.96),w_pad=2.3)
    fig.savefig(ROOT/'recovery.png',dpi=155,bbox_inches='tight')
    plt.close(fig)

    fig, axes=plt.subplots(3,10,figsize=(11,3.8))
    for row, key in enumerate(('noise','global','local')):
        for j, ax in enumerate(axes[row]):
            if row==0: ax.set_title(('A · ' if j<5 else 'B · ')+str(samples['labels'][j]))
            ax.imshow(samples[key][j].reshape(8,8),cmap='gray_r',vmin=0,vmax=1)
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values(): spine.set_visible(False)
            if j==0: ax.set_ylabel(LABELS[key],rotation=0,ha='right',va='center',labelpad=9)
    fig.suptitle('Один стартовый шум, два способа генерации',fontweight='bold',size=16)
    fig.tight_layout(rect=(0,0,1,.95),pad=.5)
    fig.savefig(ROOT/'dreams.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    df = pd.read_csv(ROOT/'runs.csv', float_precision='round_trip')
    probes = pd.read_csv(ROOT/'probes.csv', float_precision='round_trip')
    main, check, diff = summaries(df,probes)
    with np.load(ROOT/'samples.npz') as samples:
        plot(df,main,check,samples)
    print(main.round(2).to_string())
    print(check.round(2).to_string())
    print(diff.query("dose == 6 or (metric == 'balanced' and reference == 'no_sleep')").round(2).to_string(index=False))


def extra_analysis(extra):
    stats = extra.groupby(['dose','method'])[METRICS].mean()*100
    stats.to_csv(ROOT/'extra_summary.csv')
    rng = np.random.default_rng(907)
    n = extra.split.nunique()
    sampled = rng.integers(0,n,size=(10000,n))
    diffs=[]
    for dose in [6,24]:
        p=extra[extra.dose==dose].groupby(['split','method'])[METRICS].mean().unstack()
        for metric in ('balanced','calibrated'):
            for test, ref in [('local','noise'),('constant','noise'),('full','noise'),('full','head'),
                              ('full','bias'),('full','constant'),('full','no_sleep'),('local','no_sleep')]:
                d=(p[(metric,test)]-p[(metric,ref)]).to_numpy()*100
                lo, hi = np.quantile(d[sampled].mean(axis=1), [.025, .975])
                diffs.append(dict(dose=dose,metric=metric,test=test,reference=ref,delta=d.mean(),
                                  low=lo,high=hi,wins=int((d>0).sum()),splits=n))
    diff = pd.DataFrame(diffs)
    diff.to_csv(ROOT/'extra_contrasts.csv',index=False)
    methods = ('no_sleep','local','noise','full','constant','head','bias')
    labels = ['Без сна','Групповой сон','Шум, жёсткие метки','Шум, цель 0,1','Серое поле, цель 0,1',
              'Только выходной слой¹','Только смещения¹']
    fig, axes=plt.subplots(1,2,figsize=(11.6,4.7),sharey=True)
    y = np.arange(len(methods))
    for ax,dose in zip(axes,(6,24)):
        v=stats.loc[dose].loc[list(methods)]
        ax.barh(y,v.balanced,color=['#495568','#00756E','#2168AC']+['#9870AA']*4,height=.58)
        for i,val in enumerate(v.balanced):
            ax.text(val+1.5,i,f'{val:.1f}',va='center',fontsize=10)
        ax.set(yticks=y,yticklabels=labels, xlim=(0,95),xlabel='Средняя точность, %',
               title=f'{dose} эпох на B')
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E4EBEF')
    axes[0].invert_yaxis()
    fig.suptitle('Нужны ли образы? Ещё 16 разбиений классов',fontweight='bold',size=15)
    fig.text(.5,.015,'¹ Вход — шум, целевая вероятность каждой цифры — 0,1. Во всех ветках с дообучением 40 шагов.',
             ha='center',size=10)
    fig.tight_layout(rect=(0,.06,1,.97))
    fig.savefig(ROOT/'extra.png',dpi=155,bbox_inches='tight')
    plt.close(fig)
    return stats, diff


if __name__ == '__main__' and (ROOT/'extra_runs.csv').exists():
    extra_analysis(pd.read_csv(ROOT/'extra_runs.csv', float_precision='round_trip'))
