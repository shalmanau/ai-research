"""Fixed-prefix review budgets, including source-cluster bootstrap with ties."""

from collections import defaultdict
import numpy as np
import pandas as pd
from methods import ordering
from corpus import hid

BOOT = 2000


def first_hits(y, answer):
    first = np.zeros(len(y), dtype=np.int8)
    positive = np.flatnonzero(y)
    if len(positive):
        first[positive[np.unique(answer[positive], return_index=True)[1]]] = 1
    return first


def div(a, b):
    return float(a) / float(b) if b else np.nan


def ap(y, p):
    # All observations at a common threshold enter together, including any tie.
    where = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    cum = y.cumsum()[where]
    increments = np.diff(np.r_[0, cum])
    return div((increments * cum / (where + 1)).sum(), cum[-1])


def measures(df, p, frac=0.1):
    p = np.asarray(p)
    rank = ordering(p, df.tie)
    y = df.y.to_numpy()[rank]
    yall = df.yall.to_numpy()[rank]
    conflict = df.conflict.to_numpy()[rank]
    words = df.words.to_numpy()[rank]
    ids = df.answer.to_numpy()[rank]
    f = first_hits(y, ids)
    k = int(frac * len(y))
    kw = int(np.searchsorted(words.cumsum(), int(frac * words.sum()), side="right"))
    return dict(
        n=len(y),
        n_bad=int(y.sum()),
        budget=k,
        n_found=int(y[:k].sum()),
        recall=div(y[:k].sum(), y.sum()),
        precision=div(y[:k].sum(), k),
        ap=ap(y, p[rank]),
        n_answers=int(df.answer.nunique()),
        n_bad_answers=int(f.sum()),
        caught_answers=int(f[:k].sum()),
        answer_recall=div(f[:k].sum(), f.sum()),
        reviewed_answers=len(set(ids[:k])),
        words_read=int(words[:k].sum()),
        words_total=int(words.sum()),
        word_budget=int(frac * words.sum()),
        word_n=kw,
        words_in_prefix=int(words[:kw].sum()),
        word_n_found=int(y[:kw].sum()),
        word_caught_answers=int(f[:kw].sum()),
        word_recall=div(y[:kw].sum(), y.sum()),
        word_answer_recall=div(f[:kw].sum(), f.sum()),
        strict_recall=div(yall[:k].sum(), yall.sum()),
        conflict_recall=div(conflict[:k].sum(), conflict.sum()) if (conflict >= 0).all() else np.nan,
    )


def metrics_frame(df, scores, fractions=(0.1,)):
    result = []
    assert df.index.equals(scores.index)
    for task, part in df.groupby("task", sort=True):
        for fraction in fractions:
            for name in scores.columns:
                values = scores.loc[part.index, name]
                result.append(
                    {"task": task, "method": name, "fraction": fraction, **measures(part, values, fraction)}
                )
    return pd.DataFrame(result)


def macro(metrics, frac=0.1):
    return (
        metrics.loc[metrics.fraction == frac]
        .groupby("method")[
            [
                "recall",
                "precision",
                "ap",
                "answer_recall",
                "word_recall",
                "word_answer_recall",
                "strict_recall",
            ]
        ]
        .mean()
    )


def resample_counts(df, reps=BOOT):
    code, labels = pd.factorize(df.source, sort=True)
    rng = np.random.default_rng(hid("bootstrap-2026-" + df.task.iloc[0]))
    n = len(labels)
    return code, rng.multinomial(n, np.full(n, 1 / n), size=reps).astype(np.int32)


def replicate_metrics(df, p, ids, counts, frac=0.1):
    """Exact prefix under resampled source multiplicity. Words are prefix costs.

    Copies of the same sentence are adjacent after sorting. A quota ending in
    the middle of those copies contributes only the number of copies that fit.
    """
    ix = ordering(p, df.tie)
    source = ids[ix]
    y = df.y.to_numpy(dtype=np.int32)[ix]
    z = first_hits(y, df.answer.to_numpy()[ix]).astype(np.int32)
    w = df.words.to_numpy(dtype=np.int32)[ix]
    out = np.empty((len(counts), 4))
    for k in range(0, len(counts), 64):
        reps = counts[k : k + 64, source]
        denom = np.column_stack(((reps * y).sum(1), (reps * z).sum(1)))
        quota = (frac * reps.sum(1)).astype(np.int32)
        cost = np.cumsum(reps, axis=1, dtype=np.int32)
        take = np.clip(quota[:, None] - cost + reps, 0, reps)
        hit = np.column_stack(((take * y).sum(1), (take * z).sum(1)))
        word_cost = np.cumsum(reps * w, axis=1, dtype=np.int32)
        word_quota = (frac * word_cost[:, -1]).astype(np.int32)
        word_take = np.clip((word_quota[:, None] - word_cost + reps * w) // w, 0, reps)
        word_hit = np.column_stack(((word_take * y).sum(1), (word_take * z).sum(1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            out[k : k + len(reps)] = np.hstack((hit / denom, word_hit / denom))
    return out


LABELS = ["recall", "answer_recall", "word_recall", "word_answer_recall"]


def contrasts(df, scores, pairs, reps=BOOT):
    """Paired differences per task and unweighted macro. Positive favors challenger."""
    rows = []
    samples = defaultdict(list)
    est = defaultdict(list)

    def summarize(task, a, b, diff, obs):
        for j, key in enumerate(LABELS):
            v = diff[:, j]
            lo, hi = np.nanpercentile(v, [2.5, 97.5])
            rows.append(
                dict(
                    task=task,
                    method=a,
                    reference=b,
                    metric=key,
                    delta=obs[j],
                    lo=lo,
                    hi=hi,
                    reps=int(np.isfinite(v).sum()),
                )
            )

    keys = sorted({m for ab in pairs for m in ab})
    for task, part in df.groupby("task", sort=True):
        ids, counts = resample_counts(part, reps)
        reps_by = {}
        point_by = {}
        for m in keys:
            p = scores.loc[part.index, m].to_numpy()
            reps_by[m] = replicate_metrics(part, p, ids, counts)
            point = measures(part, p)
            point_by[m] = np.array([point[k] for k in LABELS])
        for a, b in pairs:
            delta = reps_by[a] - reps_by[b]
            point = point_by[a] - point_by[b]
            samples[a, b].append(delta)
            est[a, b].append(point)
            summarize(task, a, b, delta, point)
    for a, b in pairs:
        summarize("macro", a, b, np.mean(samples[a, b], axis=0), np.mean(est[a, b], axis=0))
    return pd.DataFrame(rows)
