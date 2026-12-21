"""Variable-width MLP on a nonstationary stream of handwritten digits."""
import os
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SEEDS = range(20)
STREAMS = ('labels', 'unique', 'pixels', 'permuted')
METHODS = ('bank', 'fresh', 'random', 'inputs', 'fresh_free', 'fixed40', 'fixed80', 'fixed20', 'experts')
PHASE, EARLY, BATCH, INTERVAL = 97, 16, 64, 8
MINW, MAXW, CACHE = 16, 40, 40
D, C = 65, 10  # 64 pixels and a constant for the hidden bias
REPEAT = [0, 1, 0, 2, 1, 2, 0]
TARGET = [3, 5, 6, 7]  # 1-based phase numbers
LR = 0.18


def data():
    x, y = load_digits(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.25,
                                    random_state=137, stratify=y)
    assert not set(train).intersection(test)
    x = (x - x[train].mean(axis=0)) / 8.0
    return np.c_[x[train], np.ones(len(train))], y[train], np.c_[x[test], np.ones(len(test))], y[test]


def environment(dataset, seed, stream):
    x, y, xt, yt = dataset
    rng = np.random.default_rng([seed, 100])
    order = range(7) if stream == 'unique' else REPEAT
    shifts = np.r_[0, rng.permutation(np.arange(1, C))[:6]]
    perms = [np.arange(D)] + [np.r_[rng.permutation(D - 1), D-1] for _ in range(6)]
    rng_labels = np.random.default_rng([seed, 501])
    maps = [np.arange(C), rng_labels.permutation(C), rng_labels.permutation(C)]
    batches = rng.integers(len(y), size=(7 * PHASE, BATCH))
    stream_data = []
    for ctx in order:
        px = perms[ctx if stream == 'pixels' else 0]
        offset = shifts[0 if stream == 'pixels' else ctx]
        labels = maps[ctx] if stream == 'permuted' else (np.arange(C) + offset) % C
        stream_data.append((x[:, px].copy(), np.eye(C)[labels[y]],
                            xt[:, px].copy(), labels[yt], ctx))
    return stream_data, batches


def neurons(n, rng):
    # One row = complete incoming + outgoing weights of one neuron
    return np.c_[rng.normal(0, 1 / np.sqrt(D), (n, D)),
                 rng.normal(0, 0.10, (n, C))]


def forward(x, w):
    h = np.tanh(x @ w[:, :D].T)
    logits = h @ w[:, D:]
    return h, logits


def residual(x, y, w):
    h, logits = forward(x, w)
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return h, y - p / p.sum(axis=1, keepdims=True)


def utility(h, r, w):
    # Minus derivative of mean cross-entropy w.r.t. a gate on each neuron
    return np.mean(h * (r @ w[:, D:].T), axis=0)


def edit(x, y, w, bank, method, step, seed, schedule, threshold=0.30):
    h, r = residual(x, y, w)
    score = utility(h, r, w)
    err = 1 - np.mean(y.argmax(axis=1) == (y-r).argmax(axis=1))
    seen = len(bank)
    if schedule is None:
        cut, add = 0, 0
        if err > threshold:
            cut = min(12, int((score < -0.003).sum()))
            add = cut + min(4, MAXW - len(w))
        elif err < 0.12:
            cut = min(2, len(w) - MINW)
    else:
        cut, add, count = schedule[step]
    drop = np.argsort(score, kind='stable')[:cut]
    removed = w[drop]
    w = np.delete(w, drop, axis=0)
    restore = np.empty(0, dtype=int)
    inspected = 0
    if add and seen and method in ('bank', 'inputs', 'random'):
        if method == 'random':
            restore = np.random.default_rng([seed, step, 199]).choice(seen, count, replace=False)
        else:
            inspected = seen
            h_bank = np.tanh(x @ bank[:, :D].T)
            u = utility(h_bank, r, bank)
            rank = np.argsort(-u, kind='stable')
            if method == 'bank':
                restore = rank[u[rank] > 0.015][:add]
            else:
                restore = rank[:count]
    k = len(restore)
    if schedule is not None and method != 'fresh':
        assert k == count
    reused = bank[restore].copy()
    if method == 'inputs':
        reused[:, D:] = 0
    bank = np.delete(bank, restore, axis=0)
    if method not in ('fresh', 'fresh_free'):
        bank = np.vstack([bank, removed])[-CACHE:]
    if add:
        # Draws indexed by step: a different number of earlier edits never
        # changes initializations for a shared later addition.
        new = neurons(add, np.random.default_rng([seed, step, 200]))
        w = np.vstack([w, reused, new[k:]])
    assert MINW <= len(w) <= MAXW and len(bank) <= CACHE
    return w, bank, dict(cut=cut, add=add, restored=k, examined=inspected,
                         error=err, available=seen, stored=len(bank))


def trial(seed, stream, method, env, schedule=None, threshold=0.30):
    stream_data, batches = env
    fixed = method.startswith('fixed')
    expert = method == 'experts'
    init = int(method[5:]) if fixed else (60 if expert else 24)
    w = neurons(80, np.random.default_rng([seed, 1000]))[:init].copy()
    if expert:
        # Non-overlapping views onto the same parameter array.
        experts = np.split(w, 3)
    bank = np.empty((0, D+C))
    key = dict(seed=seed, stream=stream, method=method)
    history, edits, plan = [], [], {}
    for phase, (x, y, xt, yt, ctx) in enumerate(stream_data, 1):
        for j in range(1, PHASE+1):
            t = (phase-1)*PHASE + j-1
            bx, by = x[batches[t]], y[batches[t]]
            if t % INTERVAL == 0:
                if expert:
                    losses = []
                    for model in experts:
                        _, z = forward(bx, model)
                        losses.append((np.logaddexp.reduce(z, axis=1) - (by*z).sum(axis=1)).mean())
                    best = int(np.argmin(losses))
                    w = experts[best]
                    event = dict(cut=0, add=0, restored=0, examined=60,
                                 error=np.nan, available=40, stored=40, expert=best)
                elif not fixed:
                    w, bank, event = edit(bx, by, w, bank, method, t, seed, schedule, threshold)
                else:
                    event = dict(cut=0, add=0, restored=0, examined=0,
                                 error=np.nan, available=0, stored=0)
                plan[t] = event['cut'], event['add'], event['restored']
                edits.append(dict(**key, step=t, phase=phase, width=len(w),
                                  span=min(INTERVAL, len(batches)-t), **event))
            h, r = residual(bx, by, w)
            dh = (r @ w[:, D:].T) * (1 - h*h)
            w[:, :D] += (LR / BATCH) * (dh.T @ bx)
            w[:, D:] += (LR / BATCH) * (h.T @ r)
            if j <= EARLY or j == PHASE:
                _, zt = forward(xt, w)
                acc = np.mean(zt.argmax(axis=1) == yt)
                history.append(dict(**key, phase=phase, context=ctx, j=j, accuracy=acc))
    return history, edits, plan


def aggregate(test, edits):
    g = ['stream', 'seed', 'method']
    early = test[(test.j <= EARLY) & test.phase.isin(TARGET)]
    final = test[test.j == PHASE]
    no_repeat = test[(test.j <= EARLY) & test.phase.isin([2,4])]
    df = pd.DataFrame(dict(early=early.groupby(g).accuracy.mean(),
                           final=final.groupby(g).accuracy.mean(),
                           first=no_repeat.groupby(g).accuracy.mean()))
    edits = edits.copy()
    edits['active'] = edits.width * edits.span
    edits['memory'] = edits.width + edits.stored
    # Matmul MACs/sample: forward and SGD, plus explicit structural screening.
    edits['cost'] = edits.active * (2*D + 3*C)
    dyn = ~edits.method.str.startswith('fixed') & (edits.method != 'experts')
    edits.loc[dyn, 'cost'] += (edits.width - edits['add'] + edits.cut)[dyn] * (D + 2*C)
    edits['cost'] += edits.examined * (D + C)
    grouped = edits.groupby(g)
    df['width'] = grouped.active.sum() / (7 * PHASE)
    df['max_memory'] = grouped.memory.max() * (D+C)
    df['mac_per_sample'] = grouped.cost.sum() / (7 * PHASE)
    df['restored'] = grouped.restored.sum()
    df['new'] = grouped['add'].sum() - df.restored
    df['removed'] = grouped.cut.sum()
    for mode in ('fresh', 'random', 'inputs'):
        np.testing.assert_array_equal(df.xs('bank', level='method').width,
                                      df.xs(mode, level='method').width)
    assert not df.isna().any().any()
    return df.reset_index()


def paired(df):
    cols = []
    def add(stream, metric, control, d, unit):
        avg = d.mean()
        half = stats.t.ppf(.975, len(d)-1) * stats.sem(d)
        cols.append(dict(stream=stream, metric=metric, control=control, unit=unit,
                         n=len(d), mean=avg, low=avg-half, high=avg+half,
                         positive=int((d>0).sum())))
    for stream in STREAMS:
        frame = df[df.stream == stream]
        for metric in ('early', 'first', 'final'):
            x = frame.pivot(index='seed', columns='method', values=metric)
            for mode in METHODS[1:]:
                add(stream, metric, mode, (x.bank - x[mode]) * 100, 'pp')
        for metric in ('width', 'mac_per_sample'):
            x = frame.pivot(index='seed', columns='method', values=metric)
            add(stream, 'saved_' + metric, 'fixed40', (1 - x.bank/x.fixed40)*100, '%')
    x = df.pivot(index='seed', columns=['method', 'stream'], values='early')
    gain = (x.bank - x.fresh) * 100
    add('labels-unique', 'early', 'fresh', gain.labels - gain.unique, 'pp')
    return pd.DataFrame(cols)


def run(seeds=SEEDS, write=True):
    dataset = data()
    hist, events = [], []
    with threadpool_limits(limits=1):
        for seed in seeds:
            for stream in STREAMS:
                env = environment(dataset, seed, stream)
                for method in METHODS:
                    shared = method in ('fresh', 'random', 'inputs')
                    h, e, plan = trial(seed, stream, method, env, schedule if shared else None)
                    if method == 'bank':
                        schedule = plan
                    hist.extend(h)
                    events.extend(e)
    test, edits = pd.DataFrame(hist), pd.DataFrame(events)
    results = aggregate(test, edits)
    intervals = paired(results)
    if write:
        for name, df in [('test',test), ('edits',edits), ('results',results), ('paired',intervals)]:
            df.to_csv(HERE / (name+'.csv'), index=False, float_format='%.10g')
    return results, intervals, test, edits


if __name__ == '__main__':
    dataframes = run()
    print(dataframes[0].groupby(['stream','method']).mean().round(4).to_string())
    print(dataframes[1].query("metric == 'early' or control == 'fixed40'").round(3).to_string())
