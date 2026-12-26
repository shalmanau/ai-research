"""Fixed risk estimators and within-answer review queues. No generator IDs as features."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from extract import load
from corpus import CACHE, hid

LEX = [
    "length",
    "n_content",
    "source_length",
    "num_passages",
    "n_sentences",
    "position",
    "is_qa",
    "unseen_ratio",
    "unseen_idf",
    "local_missing",
    "top_missing",
    "oov_names",
    "names",
    "digits",
    "novel_digits",
    "bigram_novelty",
    "question_overlap",
    "bm25",
    "bm25_second",
    "negations",
    "avg_idf",
    "n_pairs",
]
NLI = ["nli_top_e", "nli_top_c", "nli_max_e", "nli_max_c", "nli_mean_e", "nli_mean_c", "nli_max_margin"]
PAIRS = ["isolated", "cross", "distance", "different_passages", "key_mismatch"]
PARAM = dict(
    objective="binary",
    metric="binary_logloss",
    max_depth=3,
    num_leaves=8,
    learning_rate=0.06,
    min_data_in_leaf=24,
    lambda_l2=1.0,
    num_threads=1,
    force_col_wise=True,
    deterministic=True,
    seed=26,
    verbosity=-1,
    feature_fraction=1.0,
    bagging_fraction=1.0,
)
FEATURES = {
    "lexical": LEX,
    "base": LEX + NLI,
    "pairs": LEX + NLI + ["pair_" + k for k in PAIRS],
    "shuffled": LEX + NLI + ["placebo_" + k for k in PAIRS],
}
QUEUE_NAMES = ["one", "discount", "independent", "first_error"]


def frame(split, n=None, tiny=False, kind="nli"):
    data = [{**m, **v} for m, v in load(kind, split, n)]
    df = pd.DataFrame(data)
    if tiny:
        t = pd.DataFrame(load("tiny", split, n))
        df = df.merge(t, on="uid", how="left", validate="one_to_one", sort=False)
    assert df.uid.is_unique and not df.isna().any().any()
    df["answer"] = df.uid.str.rsplit(":", n=1).str[0]
    assert (df.groupby("answer").source.nunique() == 1).all()
    df["tie"] = np.array([hid("tie-" + s) for s in df.uid], dtype=np.uint64)
    return df


def train(x, y):
    # A fresh Dataset prevents binning from seeing validation/test examples.
    return lgb.train(PARAM, lgb.Dataset(x, label=np.asarray(y, dtype=np.int8)), num_boost_round=80)


def predict(m, x):
    return m.predict(x, num_threads=1, validate_features=True)


def oof_base(fit):
    pred = np.full(len(fit), np.nan)
    fold = np.array([hid("fold-" + k) % 5 for k in fit.source])
    for h in range(5):
        val = fold == h
        if not val.any():
            continue
        tr = fit.loc[~val]
        assert not set(fit.loc[val, "source"]) & set(tr.source)
        m = train(tr[FEATURES["base"]], tr.y)
        pred[val] = predict(m, fit.loc[val, FEATURES["base"]])
    assert np.isfinite(pred).all()
    return pred


def ordering(p, tie):
    return np.lexsort((np.asarray(tie), -np.asarray(p)))


def queue_features(df, p, training=False):
    """Estimate first-error marginal rewards without using held-out labels."""
    n = len(p)
    p = np.asarray(p, dtype=float)
    code, _ = pd.factorize(df.answer)
    tie = df.tie.to_numpy()
    idx = np.lexsort((tie, -p, code))
    chunks = np.split(idx, 1 + np.flatnonzero(np.diff(code[idx])))
    columns = [
        "risk",
        "rank",
        "size",
        "prior_max",
        "prior_sum",
        "survival",
        "independent",
        "mean",
        "best_gap",
        "qa",
        "length",
        "unseen",
        "entailment",
        "same_witness",
    ]
    x = np.zeros((n, len(columns)))
    target = np.zeros(n, dtype=np.int8) if training else None
    y = df.y.to_numpy() if training else None
    task = df.is_qa.to_numpy()
    length = df.length.to_numpy()
    unseen = df.unseen_idf.to_numpy()
    entail = df.nli_max_e.to_numpy()
    pick = df.nli_witness.to_numpy()
    loccols = lambda base: df[[f"{base}_{i}" for i in range(3)]].to_numpy()[np.arange(n), pick]
    passage, start, end = loccols("passage"), loccols("start"), loccols("end")
    for group in chunks:
        q = p[group]
        prev = 0.0
        survive = 1.0
        largest = q[0]
        avg = q.mean()
        prior_bad = False
        for rank, i in enumerate(group):
            before = group[:rank]
            if rank:
                repeat = (
                    (passage[before] == passage[i]) & (start[before] < end[i]) & (start[i] < end[before])
                ).mean()
            else:
                repeat = 0.0
            x[i] = [
                p[i],
                rank,
                len(group),
                largest if rank else 0.0,
                prev,
                survive,
                p[i] * survive,
                avg,
                largest - p[i],
                task[i],
                length[i],
                unseen[i],
                entail[i],
                repeat,
            ]
            if training:
                target[i] = int(y[i] and not prior_bad)
                prior_bad = prior_bad or bool(y[i])
            prev += p[i]
            survive *= 1.0 - p[i]
    return pd.DataFrame(x, columns=columns), target, chunks


def simple_queues(df, p):
    p = np.asarray(p, dtype=float)
    code, _ = pd.factorize(df.answer)
    order = np.lexsort((df.tie, -p, code))
    r = np.zeros(len(df), dtype=int)
    r[order] = np.arange(len(df)) - np.repeat(
        np.r_[0, 1 + np.flatnonzero(np.diff(code[order]))], np.bincount(code)
    )
    return {"one": p + 2.0 * (r == 0), "discount": np.log(np.clip(p, 1e-12, 1.0)) - r * np.log(2)}


def fit_models(fit, queue=True, export=None):
    models = {name: train(fit[cols], fit.y) for name, cols in FEATURES.items()}
    if queue:
        qx, qy, _ = queue_features(fit, oof_base(fit), training=True)
        models["first_error"] = train(qx, qy)
    if export is not None:
        export = Path(export)
        export.mkdir(exist_ok=True, parents=True)
        for k, m in models.items():
            m.save_model(str(export / f"{k}.txt"))
    return models


def score(df, models):
    res = {
        "length": df.length.to_numpy(),
        "novelty": df.unseen_idf.to_numpy(),
        "nli": -df.nli_max_e.to_numpy(),
        "nli_margin": -df.nli_max_margin.to_numpy(),
    }
    for k, cols in FEATURES.items():
        res[k] = predict(models[k], df[cols])
    if "first_error" in models:
        p = res["base"]
        qx, _, groups = queue_features(df, p, training=False)
        res.update(simple_queues(df, p))
        res["independent"] = qx.independent.to_numpy()
        v = predict(models["first_error"], qx)
        for g in groups:
            v[g] = np.minimum.accumulate(v[g]) - np.arange(len(g)) * 1e-11
        res["first_error"] = v
    if "tiny_max" in df:
        t = df.tiny_max.to_numpy()
        res["tiny"] = t
        res["tiny_top3"] = df.tiny_top3.to_numpy()
        res.update({"tiny_" + k: v for k, v in simple_queues(df, t).items()})
    return pd.DataFrame(res)
