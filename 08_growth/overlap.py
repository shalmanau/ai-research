"""Exploratory follow-up: manipulate overlap in naming rules in held-out seeds."""
import growth as g
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations
from threadpoolctl import threadpool_limits

LEVELS = (0, 1, 2, 4, 6, 7)
FOLLOW_SEEDS = range(100, 120)


def controlled_env(dataset, seed, shared):
    x, y, xt, yt = dataset
    rng = np.random.default_rng([seed, 621])
    order = rng.permutation(10)
    moving = order[shared:]
    offsets = rng.choice(np.arange(1, len(moving)), size=2, replace=False)
    maps = np.tile(np.arange(10), (3,1))
    for k, shift in enumerate(offsets, start=1):
        maps[k, moving] = np.roll(moving, shift)
    assert all((u == v).sum() == shared for u, v in combinations(maps,2))
    seq = [(x, np.eye(10)[maps[c,y]], xt, maps[c,yt], c) for c in g.REPEAT]
    batches = np.random.default_rng([seed, 628]).integers(len(y), size=(7*g.PHASE, g.BATCH))
    return seq, batches


def ci(sample):
    mean = sample.mean()
    half = stats.t.ppf(.975, len(sample)-1) * stats.sem(sample)
    return dict(mean=mean, low=mean-half, high=mean+half, positive=int((sample>0).sum()))


def follow():
    main = pd.read_csv(g.HERE / 'results.csv')
    x = main[main.stream=='permuted'].pivot(index='seed',columns='method', values='early')
    discovery = pd.DataFrame(dict(advantage_pp=(x.bank-x.experts)*100))
    shared = []
    for seed in discovery.index:
        rng = np.random.default_rng([seed,501])
        maps = [np.arange(10),rng.permutation(10),rng.permutation(10)]
        shared.append(np.mean([(a==b).mean() for a,b in combinations(maps,2)]))
    discovery['fraction_common'] = shared
    discovery.to_csv(g.HERE / 'discovery.csv')
    rho = stats.spearmanr(discovery.advantage_pp, discovery.fraction_common).statistic
    print('Поисковое наблюдение, ранговая корреляция', round(rho,3))

    dataset = g.data()
    records = []
    with threadpool_limits(limits=1):
        for seed in FOLLOW_SEEDS:
            for n in LEVELS:
                env = controlled_env(dataset, seed, n)
                for method in ('bank','experts','fixed20'):
                    history, edits, _ = g.trial(seed, 'overlap', method, env)
                    early = np.mean([r['accuracy'] for r in history if r['phase'] in g.TARGET and r['j']<=g.EARLY])
                    end = np.mean([r['accuracy'] for r in history if r['j']==g.PHASE])
                    width = sum(r['width']*r['span'] for r in edits)/(7*g.PHASE)
                    peak = max(r['width'] + r['stored'] for r in edits)
                    expert_count = len(set(r['expert'] for r in edits if 'expert' in r))
                    records.append(dict(seed=seed, n=n, method=method, early=early, final=end,
                                        width=width, peak=peak, expert_count=expert_count))
    df = pd.DataFrame(records)
    df.to_csv(g.HERE / 'overlap.csv', index=False)
    x = df.pivot(index=['n','seed'], columns='method',values='early')*100
    d = (x.bank-x.experts).unstack(level=0)
    pairs = [dict(contrast=str(n), **ci(d[n])) for n in LEVELS]
    pairs.append(dict(contrast='4-0', **ci(d[4]-d[0])))
    paired = pd.DataFrame(pairs)
    paired.to_csv(g.HERE / 'overlap_paired.csv', index=False)
    return df, paired


def plot(df, paired):
    from figures import BLUE, ORANGE, GRAY, style, plt, save
    style()
    fig, (a, b) = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for method, color, label in [('bank',BLUE,'Банк'),('experts',ORANGE,'3 сети × 20'),('fixed20',GRAY,'Фикс. 20')]:
        sub = df[df.method==method].groupby('n').early.mean()*100
        a.plot(LEVELS,sub,'o-',color=color,label=label,lw=2,ms=5)
    a.legend(frameon=False, loc='lower right')
    a.set(title='Ранняя точность',ylabel='% правильных ответов')
    b.axhline(0,color=GRAY,lw=1,ls='--')
    t = paired.iloc[:-1]
    b.errorbar(LEVELS,t['mean'],yerr=t.high-t['mean'],fmt='o-',color=BLUE,capsize=4,lw=2)
    b.set(title='Банк минус три эксперта',ylabel='Разность, п. п.')
    for ax in (a,b):
        ax.grid(axis='y', color='#d7e0e9',lw=.7)
        ax.set(xticks=LEVELS,xlabel='Число общих меток из 10',xlim=(-.25,7.25))
    save(fig,'overlap.png')


if __name__ == '__main__':
    df, paired = follow()
    print(df.groupby(['n','method']).mean().round(4).to_string())
    print(paired.round(3).to_string())
    plot(df, paired)


def sensitivity():
    reference = pd.read_csv(g.HERE / 'overlap.csv')
    experts = reference.query("method=='experts'").set_index(['seed','n']).early
    dataset = g.data()
    records = []
    with threadpool_limits(limits=1):
        for seed in FOLLOW_SEEDS:
            for n in LEVELS:
                env = controlled_env(dataset, seed, n)
                for th in (.20,.40):
                    history, edits, _ = g.trial(seed, 'overlap', 'bank', env, threshold=th)
                    early = np.mean([r['accuracy'] for r in history if r['phase'] in g.TARGET and r['j']<=g.EARLY])
                    records.append(dict(seed=seed,n=n,threshold=th,early=early))
    base = reference.query("method=='bank'")[['seed','n','early']].assign(threshold=.30)
    df = pd.concat([pd.DataFrame(records),base],ignore_index=True)
    df = df.join(experts.rename('expert_accuracy'),on=['seed','n'])
    df['gain_pp'] = (df.early-df.expert_accuracy)*100
    df.to_csv(g.HERE / 'thresholds.csv',index=False)
    return df.groupby(['threshold','n']).gain_pp.mean().unstack()
