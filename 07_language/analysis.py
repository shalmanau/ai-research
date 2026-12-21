"""Парные сравнения по инициализациям и две иллюстрации для отчёта."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ORDER = ['base', 'budget', 'local', 'parallel', 'placebo']
LABEL = ['Без штрафа', 'Бюджет', 'По рёбрам', 'По классам', 'Плацебо']
DARK = '#172d46'
COLORS = ['#486582', '#ca7134', '#8563ac', '#018978', '#8e969f']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': DARK,
                     'axes.labelcolor': DARK, 'xtick.color': DARK, 'ytick.color': DARK})


def compare(data):
    rng = np.random.default_rng(108)
    draws = rng.integers(0, 12, size=(20000, 12))
    tests = [('budget', 'base', 'one_edit'), ('budget', 'base', 'distinct'),
             ('parallel', 'base', 'test'), ('parallel', 'local', 'test'),
             ('parallel', 'placebo', 'test'), ('parallel', 'base', 'swap'),
             ('parallel', 'local', 'swap'), ('parallel', 'placebo', 'swap'),
             ('parallel', 'wrong', 'swap')]
    rows = []
    for a, b, metric in tests:
        wide = data.pivot(index='seed', columns='mode', values=metric)
        ref = (wide[b] if b != 'wrong' else
               data[data['mode'] == 'parallel'].set_index('seed')['wrong'])
        diff = (wide[a]-ref).to_numpy()
        if metric != 'distinct':
            diff *= 100
        lo, hi = np.percentile(diff[draws].mean(1), [2.5, 97.5])
        rows.append(dict(method=a, reference=b, metric=metric, delta=diff.mean(), lo=lo,
                         hi=hi, wins=(diff > 0).sum(), ties=(diff == 0).sum()))
    result = pd.DataFrame(rows)
    result.to_csv('paired.csv', index=False)
    return result


def plots(data, codes):
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.65), sharey=True)
    for ax, metric, title in zip(axs, ['one_edit', 'test', 'swap'],
                                ['Соседи с одной правкой', 'Новые объекты', 'Пересадка символа']):
        for k, method in enumerate(ORDER):
            x = data.loc[data['mode'] == method, metric].values * 100
            ax.scatter(x, k+np.linspace(-.19, .19, len(x)), s=21,
                       color=COLORS[k], alpha=.54, linewidths=0)
            ax.scatter(x.mean(), k, marker='D', s=70, color=COLORS[k],
                       edgecolor='white', linewidths=1)
            ax.text(110, k, f'{x.mean():.1f}', va='center', ha='left', fontweight='bold',
                    color=COLORS[k])
        ax.set_yticks(range(5), LABEL)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(-4, 130)
        ax.set_ylim(4.5, -.5)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e3e8ec')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.set_title(title, fontsize=11, weight='bold', color=DARK, loc='left', pad=12)
    fig.subplots_adjust(left=.117, right=.985, bottom=.17, top=.74, wspace=.12)
    fig.text(.028, .895, 'Когда достаточно заменить один символ?', fontsize=17, weight='bold')
    fig.text(.028, .045, 'Точки — 12 инициализаций. Ромб и число справа — среднее, %.  '
                        'Первый тест на обучении, два последних на отложенных комбинациях.', fontsize=9)
    fig.savefig('experiments.png', dpi=180, facecolor='white')
    plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(10, 4))
    records = []
    for ax, name in zip(axs, ['base', 'parallel', 'parallel']):
        seed = 0 if ax is not axs[-1] else 2
        d = codes.query('seed == @seed and mode == @name and split == "train"')
        mi = np.zeros((3, 3))
        for i, f in enumerate('abc'):
            for j, slot in enumerate('ijk'):
                freq = pd.crosstab(d[f], d[slot], normalize=True).to_numpy()
                denom = freq.sum(0)[None, :] * freq.sum(1)[:, None]
                nz = freq > 0
                mi[i, j] = max(0.0, (freq[nz] * np.log2(freq[nz] / denom[nz])).sum())
                records.append(dict(seed=seed, mode=name, attr=f, slot=slot, bits=mi[i, j]))
        ax.imshow(mi, vmin=0, vmax=np.log2(5), cmap='BuGn', aspect='auto')
        ax.set_xticks([0, 1, 2], ['1', '2', '3'])
        ax.set_yticks([0, 1, 2], ['A', 'B', 'C'])
        ax.tick_params(length=0)
        ax.set_xlabel('Позиция символа')
        ax.set_title(f'{LABEL[ORDER.index(name)]}, seed {seed}', fontsize=11, color=DARK)
        ax.spines[:].set_visible(False)
        for i, j in np.ndindex(3, 3):
            ax.text(j, i, f'{mi[i, j]:.2f}', ha='center', va='center',
                    color='white' if mi[i, j] > 1.4 else DARK, weight='bold')
    pd.DataFrame(records).to_csv('information.csv', index=False)
    fig.subplots_adjust(left=.055, right=.97, bottom=.21, top=.72, wspace=.2)
    fig.text(.03, .89, 'Что сообщает каждая позиция?', fontsize=16, weight='bold')
    fig.text(.03, .035, 'Взаимная информация с признаком на 100 обучающих объектах, в битах. '
                       'Максимум log₂ 5 ≈ 2,32.', fontsize=9)
    fig.savefig('grammar.png', dpi=180, facecolor='white')
    plt.close(fig)


def summarize(data):
    metrics = ['train', 'test', 'distinct', 'one_edit', 'swap', 'wrong', 'topsim', 'bits']
    summary = data.groupby('mode')[metrics].mean().loc[ORDER]
    summary.to_csv('summary.csv')
    return summary


def plot_noise(data, robust):
    fixed = data.loc[data['mode'] == 'parallel'].copy()
    fixed['changed_nodes'] = 0
    all_runs = pd.concat([fixed, robust], ignore_index=True)
    by_seed = all_runs.pivot(index='seed', columns='changed_nodes', values='test')*100
    baseline = data.loc[data['mode'] == 'base','test'].mean()*100
    fig, ax = plt.subplots(figsize=(8, 4))
    x = by_seed.columns.to_numpy()
    y = by_seed.mean().values
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#edf1f3')
    for row in by_seed.values:
        ax.plot(x, row, '.-', color='#a5c4c0', lw=.9, alpha=.68)
    ax.axhline(baseline, ls='--', lw=1.5, color=COLORS[0])
    ax.text(50, baseline+2, f'Без подсказки  {baseline:.1f}%', ha='right',
            color=COLORS[0], fontsize=10)
    ax.plot(x, y, 'o-', color=COLORS[3], lw=2.2, zorder=5)
    for idx, (u, v) in enumerate(zip(x, y)):
        ax.annotate(f'{v:.1f}%', (u, v), xytext=(12 if idx < 2 else 1, 7),
                    textcoords='offset points', weight='bold', color=COLORS[3])
    ax.set_xlim(-2,56)
    ax.set_ylim(-3,107)
    ax.set_xticks(x)
    ax.set_xlabel('Доля вершин с неверной привязкой к объектам, %', labelpad=10)
    ax.set_ylabel('Точность на новых тройках, %')
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title('Когда подсказка начинает мешать?', weight='bold', fontsize=15, color=DARK,
                 loc='left', pad=12)
    fig.subplots_adjust(bottom=.24, top=.86, left=.10, right=.97)
    fig.text(.10,.03,'Тонкие линии — 12 инициализаций. Зелёная линия — среднее. Проверены четыре уровня искажения.',fontsize=9)
    fig.savefig('noise.png',dpi=180,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    data = pd.read_csv('results.csv')
    print(summarize(data).round(4).to_string())
    print(compare(data).round(3).to_string(index=False))
    plots(data, pd.read_csv('codes.csv'))
    plot_noise(data, pd.read_csv("robustness.csv"))
