"""Train-only pilot, hash-locked test evaluation, and license-conscious traces."""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from budget import contrasts, macro, metrics_frame
from methods import frame, fit_models, predict, score, train, simple_queues, LEX
from corpus import CACHE
from extract import selection

OUT = Path("results")
FROZEN = Path("freeze.json")
PILOT = OUT / "pilot.json"
SIMPLE = ["base", "one", "discount", "independent"]
LOCK_FILES = [
    "fixtures.json",
    "preregistration.md",
    "pilot.md",
    "queue_plan.md",
    "controls.md",
    "diagnostics.md",
    "transfer.md",
    "correction.md",
    "value_plan.md",
    "value.py",
    "blind_worker.py",
    "receive_blind.py",
    "kaggle_factcheck_cpu.py",
    "plan.sha256",
    "corpus.py",
    "features.py",
    "nli.py",
    "tiny.py",
    "extract.py",
    "methods.py",
    "budget.py",
    "experiment.py",
    "checks.py",
    "results/pilot.json",
]
TRACE = [
    "uid",
    "source",
    "task",
    "domain",
    "model",
    "a",
    "b",
    "words",
    "y",
    "yall",
    "conflict",
    "nli_witness",
    "tiny_a",
    "tiny_b",
    "tiny_input",
    "n_pairs",
    "pair_isolated",
    "local_missing",
    "unseen_idf",
    "nli_max_e",
    "names",
    "digits",
    "novel_digits",
    "oov_names",
] + [f"{s}_{k}" for k in range(3) for s in ("passage", "start", "end")]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_plans():
    for line in Path("plan.sha256").read_text().splitlines():
        expected, name = line.split()
        if digest(name) != expected:
            raise RuntimeError(f"Protocol changed: {name}")


def write_json(path, d):
    Path(path).write_text(json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n")


def export_trace(name, df, scores):
    cols = [x for x in TRACE if x in df]
    assert df.index.equals(scores.index)
    tx = pd.concat([df[cols], scores.add_prefix("score_")], axis=1)
    tx.to_csv(
        OUT / f"{name}_scores.tsv.gz",
        index=False,
        sep="\t",
        compression={"method": "gzip", "compresslevel": 5, "mtime": 0},
    )


def export_metrics(name, df, scores):
    metrics = metrics_frame(df, scores, (0.05, 0.10, 0.20))
    metrics.to_csv(OUT / f"{name}_metrics.csv", index=False, float_format="%.10g")
    summary = macro(metrics)
    summary.to_csv(OUT / f"{name}_macro.csv", float_format="%.10g")
    export_trace(name, df, scores)
    print(name, summary.round(4).to_string(), sep="\n")
    return summary


def pilot():
    fit = frame("fit", 100)
    dev = frame("dev", 80)
    assert not set(fit.source) & set(dev.source)
    first = score(dev, fit_models(fit, queue=False))
    primary = metrics_frame(dev, first)
    primary.to_csv(OUT / "stage_a.csv", index=False, float_format="%.10g")
    m = macro(primary)
    gain = float(m.loc["pairs", "recall"] - m.loc["base", "recall"])
    proceed = bool(dev.y.sum() >= 50 and gain >= 0.01)
    print("A pilot gate", proceed, "delta", gain)
    # Queue work is conditional if A fails, descriptive otherwise.
    models = fit_models(fit, queue=True)
    scores = score(dev, models)
    assert np.array_equal(first.values, scores[first.columns].values)
    m = export_metrics("pilot", dev, scores)
    best = m.loc[SIMPLE, "answer_recall"].idxmax()
    decision = dict(
        n_fit=len(fit),
        n_fit_sources=int(fit.source.nunique()),
        n_dev=len(dev),
        n_dev_sources=int(dev.source.nunique()),
        n_dev_positive=int(dev.y.sum()),
        gain_pairs_vs_base=gain,
        gate_A=proceed,
        best_simple=best,
        first_error_vs_best=float(m.loc["first_error", "answer_recall"] - m.loc[best, "answer_recall"]),
        primary="A" if proceed else "B",
    )
    if FROZEN.exists():
        if decision != json.loads(PILOT.read_text()):
            raise RuntimeError("Pilot result differs from the locked run")
    else:
        write_json(PILOT, decision)
    print(decision)


def compare_pairs(best):
    pairs = [
        ("pairs", "base"),
        ("pairs", "shuffled"),
        ("pairs", "tiny"),
        ("pairs", "lexical_full"),
        ("base", "nli"),
        ("cascade_25", "base"),
        ("cascade_25", "lexical_full"),
        ("lexical_full", "base"),
        ("tiny", "base"),
        ("lexical_full", "tiny"),
        ("first_error", best),
        ("first_error", "base"),
        ("one", "base"),
        ("discount", "base"),
        ("independent", "base"),
        ("tiny_one", "tiny"),
        ("tiny_discount", "tiny"),
        ("lexical_full_one", "lexical_full"),
        ("lexical_full_discount", "lexical_full"),
    ]
    return list(dict.fromkeys(pairs))


def check_lock():
    d = json.loads(FROZEN.read_text())
    for name, value in d["sha256"].items():
        if digest(name) != value:
            raise RuntimeError(f"Locked file changed: {name}")
    return d


def freeze():
    if FROZEN.exists():
        check_lock()
        return
    choice = json.loads(PILOT.read_text())
    write_json(
        FROZEN,
        dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            sha256={k: digest(k) for k in LOCK_FILES},
            primary=choice["primary"],
            comparisons=compare_pairs(choice["best_simple"]),
        ),
    )


def additional_metrics(label, df, scores):
    parts = []

    def add(part, kind, group):
        x = metrics_frame(part, scores.loc[part.index])
        x["group_var"] = kind
        x["group"] = group
        parts.append(x)

    for k in ["domain", "model"]:
        for g, part in df.groupby(k):
            add(part, k, g)
    add(df.loc[df.words >= 4], "length", "4plus")
    for slice_name, mask in [
        ("all_terms", (df.n_pairs > 0) & (df.unseen_idf < 1.0e-8)),
        ("all_names_digits", (df.names + df.digits >= 2) & (df.novel_digits == 0) & (df.oov_names == 0)),
    ]:
        if mask.any():
            add(df.loc[mask], "grounded", slice_name)
    pd.concat(parts).to_csv(OUT / f"{label}_groups.csv", index=False, float_format="%.10g")


def final():
    frozen = check_lock()
    fit = frame("fit", 100)
    models = fit_models(fit, queue=True, export="models")
    full = frame("fit", kind="lex")
    full_model = train(full[LEX], full.y)
    full_model.save_model("models/lexical_full.txt")
    used = set(full.source)
    del full
    for split in ("ragtest", "franktest"):
        df = frame(split, tiny=True)
        assert not used.intersection(df.source)
        scores = score(df, models)
        scores["lexical_full"] = predict(full_model, df[LEX])
        for k, v in simple_queues(df, scores.lexical_full).items():
            scores["lexical_full_" + k] = v
        # Simulate scoring only the top lexical quarter with NLI.
        gate = np.zeros(len(df), dtype=bool)
        for task, part in df.groupby("task"):
            order = np.lexsort((part.tie.to_numpy(), -scores.loc[part.index, "lexical_full"].to_numpy()))
            gate[part.index.to_numpy()[order[: len(part) // 4]]] = True
        scores["cascade_25"] = np.where(gate, 2.0 + scores.base, scores.lexical_full)
        export_metrics(split, df, scores)
        additional_metrics(split, df, scores)
        stats = contrasts(df, scores, frozen["comparisons"])
        stats.to_csv(OUT / f"{split}_differences.csv", index=False, float_format="%.10g")
        print(
            stats[(stats.task == "macro") & stats.metric.isin(["recall", "answer_recall"])]
            .round(4)
            .to_string(index=False)
        )
    costs = []
    for phase in ("lex", "nli", "tiny"):
        for split in ("ragtest", "franktest"):
            by_source = CACHE / "extract" / f"{phase}_{split}"
            times = [json.loads(p.read_text()) for p in by_source.glob("*.timing")]
            if len(times) != len(list(selection(split))):
                raise ValueError(f"Missing timing of {phase} {split}")
            costs.append(
                dict(
                    phase=phase,
                    split=split,
                    sources=len(times),
                    answers=sum(q["answers"] for q in times),
                    sentences=sum(q["sentences"] for q in times),
                    nli_pairs=sum(q.get("nli_pairs", 0) for q in times),
                    nli_truncated=sum(q.get("nli_truncated", 0) for q in times),
                    cpu_seconds=sum(q["cpu"] for q in times),
                    wall_seconds=sum(q["wall"] for q in times),
                    peak_RSS_MiB=max(q["rss"] for q in times) / 1024,
                )
            )
    pd.DataFrame(costs).to_csv(OUT / "timing.csv", index=False, float_format="%.8g")
    write_json(
        OUT / "result_files.json",
        {str(p): digest(p) for p in sorted(OUT.glob("*")) if p.name != "result_files.json"},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "freeze", "final"])
    args = parser.parse_args()
    validate_plans()
    OUT.mkdir(exist_ok=True)
    {"pilot": pilot, "freeze": freeze, "final": final}[args.stage]()


if __name__ == "__main__":
    main()
