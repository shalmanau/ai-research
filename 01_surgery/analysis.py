"""Итоговые таблицы и рисунки, без повторного обучения."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS = ['target_recall', 'other_acc', 'target_fpr', 'accuracy', 'agreement', 'rmse']
PAIRS = [
    ('random_lesion', 'lesion'), ('other_lesion', 'lesion'),
    ('graft_target', 'graft_random'), ('graft_target', 'graft_other'),
    ('noise', 'sign_backup'), ('noise', 'bias'), ('noise', 'shuffled'),
    ('noise', 'graft_target'), ('noise', 'intact'), ('real', 'absent'),
    ('real', 'noise'), ('aligned_target', 'graft_target'),
    ('aligned_target', 'aligned_random'), ('noise', 'aligned_target'),
]
COLORS = {'intact':'#223047', 'lesion':'#b73f36', 'random_lesion':'#d68418',
          'graft_target':'#4753a6', 'graft_random':'#7c81ae',
          'aligned_target':'#8850ac', 'sign_backup':'#bc690c', 'bias':'#5c687d',
          'noise':'#008277', 'real':'#386887'}
LABELS = {'intact':'До удаления', 'lesion':'Целевое удаление', 'random_lesion':'Случайное удаление',
          'graft_target':'Целевой донор', 'graft_random':'Случайный блок',
          'aligned_target':'Донор с выравниванием', 'sign_backup':'Знаки весов',
          'bias':'Смещение', 'noise':'Ответы на шум', 'real':'Ответы на цифры'}


def summarize(df, folder='.'):
    # Цифры не считаются независимыми повторами. Сначала усредняем их внутри seed.
    seeds = df.groupby(['variant','k','method','seed'])[METRICS].mean().reset_index()
    means = seeds.groupby(['variant','k','method'])[METRICS].mean().reset_index()
    means.to_csv(Path(folder)/'means.csv', index=False)
    rng = np.random.default_rng(42)
    pairs = []
    for (name,k), g in seeds.groupby(['variant','k']):
        ids = rng.integers(g.seed.nunique(), size=(10000, g.seed.nunique()))
        for metric in METRICS[:-1]:
            pivot = g.pivot(index='seed', columns='method', values=metric)
            for a,b in PAIRS:
                if a not in pivot or b not in pivot:
                    continue
                diff = 100 * (pivot[a] - pivot[b]).to_numpy()
                lo, hi = np.quantile(diff[ids].mean(1), [.025, .975])
                pairs.append(dict(variant=name, k=k, metric=metric, first=a, second=b,
                                  n_seeds=len(diff), delta_pp=diff.mean(), lo_pp=lo, hi_pp=hi,
                                  positive=int((diff>0).sum())))
    pairs = pd.DataFrame.from_records(pairs)
    pairs.to_csv(Path(folder)/'contrasts.csv', index=False)
    return seeds, means, pairs


def style(ax):
    ax.spines[['top','right','left']].set_visible(False)
    ax.spines['bottom'].set_color('#c3cdd5')
    ax.tick_params(length=0, labelcolor='#20344a', pad=6)
    ax.grid(axis='y', color='#e2e7ec', zorder=0)
    ax.set_axisbelow(True)


def draw(seeds, means, folder='.'):
    plt.rcParams.update({'font.size':10, 'axes.titleweight':'bold',
                         'text.color':'#20344a', 'axes.titlecolor':'#20344a'})
    pilot = means.query("variant == 'pilot'")
    fig, axs = plt.subplots(1, 2, figsize=(11,4.7))
    for ax, title, methods in zip(axs, ['Повреждение', 'После восстановления'],
            [['intact','random_lesion','lesion'],
             ['real','noise','graft_target','bias','sign_backup','graft_random']]):
        style(ax)
        for method in methods:
            g = pilot[pilot.method == method]
            ax.plot(g.k, 100*g.target_recall, 'o-', color=COLORS[method], lw=2,
                    markersize=5, label=LABELS[method])
        ax.set_title(title, loc='left', pad=10)
        ax.set_xticks([8,16,24])
        ax.set_xlabel('Число удалённых нейронов из 96', labelpad=8)
        ax.set_yticks(range(0,101,20))
        ax.set_ylim(-3,104)
        ax.legend(loc='upper left', bbox_to_anchor=(-.04,-.24), ncol=2, frameon=False,
                  fontsize=9, columnspacing=1.5)
    axs[0].set_ylabel('Полнота целевого класса, %', labelpad=7)
    fig.subplots_adjust(bottom=.35, top=.91, left=.08, right=.97)
    fig.savefig(Path(folder)/'dose.png', dpi=160, bbox_inches='tight')
    plt.close(fig)

    methods = ['intact','lesion','graft_random','graft_target','aligned_target',
               'sign_backup','noise','real']
    fig, axs = plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    for i, (ax, variant, title) in enumerate(zip(axs,['uci','deep'],
              ['Один скрытый слой','Два скрытых слоя'])):
        ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_title(title, loc='left', pad=12)
        for j, method in enumerate(methods):
            d = seeds[(seeds.variant==variant)&(seeds.method==method)]
            if d.empty:
                ax.text(3,j,'не требуется',va='center', color='#627185')
                continue
            values = d.target_recall.to_numpy()*100
            ax.scatter(values,j+np.linspace(-.15,.15,len(d)),s=15,
                       color=COLORS[method],alpha=.45,linewidth=0,zorder=3)
            ax.plot(values.mean(),j,'D',markersize=7, color=COLORS[method],
                    markeredgecolor='white',zorder=4)
            ax.text(114,j,f'{values.mean():.1f}'.replace('.', ','),va='center',ha='right',fontweight='bold',
                    color=COLORS[method])
        ax.set_yticks(range(len(methods)), [LABELS[m] for m in methods])
        ax.set_xlim(-4,116)
        ax.set_xticks(range(0,101,25))
        ax.grid(axis='x', color='#e2e7ec',zorder=0)
        ax.set_xlabel('Полнота целевого класса, %', labelpad=10)
    axs[0].invert_yaxis()
    fig.text(.01,.01,'Каждая точка — среднее по 10 цифрам для пары сетей. Ромб — среднее по 10 парам. Удалено 16 нейронов.',fontsize=9)
    fig.subplots_adjust(bottom=.18,top=.9,left=.22,right=.98,wspace=.10)
    fig.savefig(Path(folder)/'writers.png',dpi=160,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    data = pd.concat([pd.read_csv(x) for x in ('runs.csv','uci.csv','deep.csv')])
    draw(*summarize(data)[:2])
