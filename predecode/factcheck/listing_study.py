"""One fixed validation and one locked test of schema-aware listing checks."""

from pathlib import Path
import csv
import gzip
import json
import resource
import sys
import time
import numpy as np
import pandas as pd
from corpus import CACHE, hid, trim
from listing_input import data, spans_for
from listing_signals import Listing
from methods import train, predict, ordering
from budget import measures, replicate_metrics, resample_counts, LABELS
from experiment import digest, write_json

OUT = Path("listing_results")
LOCK = Path("listing_freeze.json")
LOCKED = [
    "listing_plan.sha256",
    "listings_plan.md",
    "listing_signals.py",
    "listing_input.py",
    "listing_study.py",
    "corpus.py",
    "budget.py",
    "methods.py",
    "tiny.py",
    "fixtures.json",
    "listing_results/validation_metrics.csv",
]
META = ["uid", "source", "task", "model", "answer", "a", "b", "words", "y", "yall", "conflict", "null_y"]
MODES = ("surface", "binary", "ternary", "permuted")
INT = ("binary_", "ternary_", "permuted_")


def entries(split):
    for k, rec, answers in data(split, blind=False):
        listing = Listing(rec["source_info"], k)
        for row in answers:
            s = row["response"]
            spans = spans_for(row, False)
            due = [
                trim(s, r["start"], r["end"])
                for r in row["labels"]
                if r.get("due_to_null") and not r.get("implicit_true")
            ]
            for j, (a, b, y, all_y, conflict) in enumerate(spans):
                z = int(any(c < b and a < d and c < d for c, d in due))
                if not z <= y:
                    raise ValueError("Null label outside error")
                txt = s[a:b]
                yield dict(
                    uid=row["id"] + ":" + str(j),
                    source="listing-" + k,
                    task="Data2txt",
                    model=row["model"],
                    answer=row["id"],
                    a=a,
                    b=b,
                    words=max(1, len(txt.split())),
                    y=y,
                    yall=all_y,
                    conflict=conflict,
                    null_y=z,
                    **listing.scan(txt, j, len(spans)),
                )


def listing_frame(split):
    path = CACHE / f"listing_{split}.csv.gz"
    if not path.exists():
        t, c = time.monotonic(), time.process_time()
        with gzip.open(path.with_suffix(".tmp"), "wt", encoding="utf-8", compresslevel=2) as f:
            w = None
            for i, row in enumerate(entries(split)):
                if not w:
                    w = csv.DictWriter(f, row.keys())
                    w.writeheader()
                w.writerow(row)
                if (i + 1) % 5000 == 0:
                    print("features", split, i + 1, round(time.monotonic() - t, 1), "s")
        path.with_suffix(".tmp").replace(path)
        write_json(
            CACHE / f"listing_{split}_time.json",
            dict(
                wall=time.monotonic() - t,
                cpu=time.process_time() - c,
                peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            ),
        )
    df = pd.read_csv(path, dtype={"answer": str, "uid": str})
    if not df.uid.is_unique or df.isna().any().any():
        raise ValueError("Incomplete feature table")
    df["tie"] = np.array([hid("tie-" + s) for s in df.uid], dtype=np.uint64)
    return df


def features(df, mode):
    raw = [k for k in df.columns if k not in META + ["tie"] and not k.startswith(INT)]
    if mode != "surface":
        raw += [k for k in df.columns if k.startswith(mode + "_")]
    assert not set(raw) & set(META)
    return raw


def models_for(fit):
    return {name: train(fit[features(fit, name)], fit.y) for name in MODES}


def evaluate(df, models, test):
    signals = {k: predict(model, df[features(df, k)]) for k, model in models.items()}
    signals["conflict_only"] = df.ternary_conflict.to_numpy()
    signals["unknown_only"] = df.ternary_unknown.to_numpy()
    if test:
        tiny = pd.read_json(
            CACHE / "listing_tiny.jsonl.gz", lines=True, compression="gzip", dtype={"uid": str}
        )
        if not tiny.uid.is_unique or set(df.uid) != set(tiny.uid):
            raise ValueError("Tiny detector output mismatch")
        if tiny.tokens.max() >= 4096:
            raise ValueError("Tiny truncation requires reporting")
        signals["tiny"] = tiny.set_index("uid").loc[df.uid, "tiny"].to_numpy()
    return pd.DataFrame(signals, index=df.index)


def report(df, signals, name):
    metrics = []
    for f in (0.05, 0.10, 0.20):
        for k in signals.columns:
            score = signals[k].to_numpy()
            r = measures(df, score, f)
            rank = ordering(score, df.tie)
            z = df.null_y.to_numpy()[rank]
            r.update(
                n_null=int(z.sum()),
                null_found=int(z[: r["budget"]].sum()),
                null_recall=z[: r["budget"]].sum() / max(1, z.sum()),
            )
            metrics.append(dict(method=k, fraction=f, **r))
    tab = pd.DataFrame(metrics)
    tab.to_csv(OUT / f"{name}_metrics.csv", index=False, float_format="%.10g")
    print(name, len(df), df.source.nunique(), df.answer.nunique())
    show = [
        "method",
        "n_bad",
        "budget",
        "n_found",
        "precision",
        "recall",
        "word_recall",
        "answer_recall",
        "n_null",
        "null_found",
        "null_recall",
    ]
    print(tab.loc[tab.fraction == 0.10, show].round(4).to_string(index=False))
    cols = META + [
        "n_mentions",
        "n_hedged",
        "ternary_conflict",
        "ternary_unknown",
        "ternary_unknown_negative",
        "ternary_unknown_positive",
    ]
    tx = pd.concat([df[cols], signals.add_prefix("score_")], axis=1)
    tx.to_csv(
        OUT / f"{name}_scores.tsv.gz",
        index=False,
        sep="\t",
        compression={"method": "gzip", "compresslevel": 5, "mtime": 0},
    )
    return tab.loc[tab.fraction == 0.10].set_index("method")


def estimate(df, signals, table):
    ids, draws = resample_counts(df)
    mat = {}
    null = df.copy(deep=False).assign(y=df.null_y)
    for k in ("ternary", "binary", "surface", "permuted", "tiny"):
        p = signals[k].to_numpy()
        main = replicate_metrics(df, p, ids, draws)
        secondary = replicate_metrics(null, p, ids, draws)[:, 0]
        mat[k] = np.column_stack((main, secondary))
    rows = []
    for other in ("binary", "surface", "permuted", "tiny"):
        change = mat["ternary"] - mat[other]
        for j, name in enumerate([*LABELS, "null_recall"]):
            d = change[:, j]
            lo_b, lo, hi, hi_b = np.nanpercentile(d, [1.25, 2.5, 97.5, 98.75])
            rows.append(
                dict(
                    method="ternary",
                    reference=other,
                    metric=name,
                    delta=table.loc["ternary", name] - table.loc[other, name],
                    lo95=lo,
                    hi95=hi,
                    lo975=lo_b,
                    hi975=hi_b,
                    reps=int(np.isfinite(d).sum()),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "test_differences.csv", index=False, float_format="%.10g")
    print(out[out.metric.isin(["recall", "null_recall"])].round(4).to_string(index=False))


def verify():
    requested, name = Path("listing_plan.sha256").read_text().split()
    if digest(name) != requested:
        raise ValueError("Plan mismatch")
    if LOCK.exists():
        before = json.loads(LOCK.read_text())
        if before != {name: digest(name) for name in LOCKED}:
            raise ValueError("Frozen experiment changed")


def validate():
    df = listing_frame("train")
    held = df.source.map(lambda k: hid(k) % 5 == 0)
    fit = df.loc[~held].reset_index(drop=True)
    dev = df.loc[held].reset_index(drop=True)
    assert not set(fit.source) & set(dev.source)
    models = models_for(fit)
    report(dev, evaluate(dev, models, False), "validation")
    if not LOCK.exists():
        write_json(LOCK, {name: digest(name) for name in LOCKED})
    verify()


def test():
    if not LOCK.exists():
        raise RuntimeError("Run validation first")
    fit = listing_frame("train")
    models = models_for(fit)
    models["ternary"].save_model("models/listing_ternary.txt")
    df = listing_frame("test")
    assert not set(fit.source) & set(df.source)
    signals = evaluate(df, models, True)
    table = report(df, signals, "test")
    estimate(df, signals, table)
    costs = {k: json.loads((CACHE / f"listing_{k}_time.json").read_text()) for k in ("test", "train", "tiny")}
    write_json(OUT / "timing.json", costs)
    write_json(
        OUT / "files.json", {str(p): digest(p) for p in sorted(OUT.glob("*")) if p.name != "files.json"}
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    verify()
    {"validate": validate, "test": test}[sys.argv[1]]()
