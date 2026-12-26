"""Verify same inputs and summarize two independent host outputs (no retraining)."""

import argparse
import csv
import gzip
import json
from itertools import permutations
import math
from pathlib import Path
import shutil
import numpy as np
from cpu_probe import digest, PINS, FILES, public_file

OUT = Path("portability")
OPT = "ORT_ENABLE_ALL"
OFF = "ORT_DISABLE_ALL"
VARIANTS = ("s8", "u8", "fp32")


def read(p):
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return json.load(f)


def verify(a, b):
    v1, v2 = a["metadata"], b["metadata"]
    assert v1["script_sha256"] == v2["script_sha256"] == digest(Path("cpu_probe.py").read_bytes())
    assert v1["inputs"] == v2["inputs"]
    assert v1["inputs"]["n"] == 277 and v1["inputs"]["n_truncated"] == 0
    assert v1["execution"] == v2["execution"]
    for k, v in PINS.items():
        assert v1["versions"][k] == v2["versions"][k] == v
    for key in a["projection"]:
        assert a["projection"][key]["graph_sha256"] == b["projection"][key]["graph_sha256"]
    all_sigs = {}
    for run in (a, b):
        for k in VARIANTS:
            m = run["results"][k]
            assert m["sha256"] == FILES[k][1]
            for opt in (OPT, OFF):
                obj = m[opt]
                assert obj["profile"]["level"] == opt
                assert len(obj["batched"]) == (277 if opt == OPT else 42)
                assert "CPUExecutionProvider" in obj["profile"]["executed_providers"]
                for key, rows in obj.items():
                    if key == "profile":
                        continue
                    sig = [tuple(r[:2]) for r in rows]
                    assert len(sig) == len(set(idx for idx, _ in sig))
                    sk = (opt, key)
                    if sk not in all_sigs:
                        all_sigs[sk] = sig
                    assert sig == all_sigs[sk], (k, sk, "input order or tensor bytes")
                    assert np.isfinite(np.array([r[2:] for r in rows], dtype=float)).all()
    assert all_sigs[OPT, "repeat"] == all_sigs[OFF, "batched"]
    for key in ("single", "wide", "bad_mask"):
        assert [x[0] for x in all_sigs[OPT, key]] == [x[0] for x in all_sigs[OPT, "repeat"]]
    return all_sigs


def pred(raw):
    # Recompute probabilities together on one host, from the three raw logits.
    z = np.asarray(raw, dtype=np.float64)
    e = np.exp(z - z.max(axis=1, keepdims=True))
    pr = e / e.sum(axis=1, keepdims=True)
    return pr, np.argmax(z, axis=1) == 1


def wilson(p, n):
    z = 1.959963984540054
    den = 1.0 + z * z / n
    x = (p + z * z / (2 * n)) / den
    w = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, x - w), min(1.0, x + w)


def shift(before, after):
    a, ha = pred(before)
    b, hb = pred(after)
    n = len(ha)
    d = np.abs(b[:, 1] - a[:, 1])
    rng = np.random.default_rng(20261226)
    lo, hi = np.percentile(d[rng.integers(0, n, size=(2000, n))].mean(1), [2.5, 97.5])
    flip = (ha != hb).mean()
    low, high = wilson(flip, n)
    return dict(
        n=n,
        flips=int((ha != hb).sum()),
        flip_rate=flip,
        flip_lo=low,
        flip_hi=high,
        p_mae=d.mean(),
        p_mae_lo=lo,
        p_mae_hi=hi,
        p_max=d.max(),
        p_bias=(b[:, 1] - a[:, 1]).mean(),
        max_logit_delta=float(np.abs(after - before).max()),
        c_logit_shift=(after[:, 0] - before[:, 0]).mean(),
        e_logit_shift=(after[:, 1] - before[:, 1]).mean(),
        n_logit_shift=(after[:, 2] - before[:, 2]).mean(),
        three_class_flip=(np.argmax(before, axis=1) != np.argmax(after, axis=1)).mean(),
    )


def alignment(x, y):
    px, _ = pred(x)
    py, _ = pred(y)
    candidates = []
    for offset in range(-2, 3):
        for perm in permutations(range(3)):
            candidate = np.roll(py[:, perm], offset, axis=0)
            candidates.append(
                (float(abs(px - candidate).mean()), abs(offset), offset, "-".join(map(str, perm)))
            )
    best, _, offset, perm = min(candidates)
    return dict(identity_mae=abs(px - py).mean(), best_mae=best, best_rotation=offset, best_permutation=perm)


def quality(x, gold):
    p, cls = pred(x)
    n = len(gold)
    ok = cls == gold
    lo, hi = wilson(ok.mean(), n)
    return dict(
        n=n,
        positive_predictions=int(cls.sum()),
        correct=int(ok.sum()),
        accuracy=ok.mean(),
        accuracy_lo=lo,
        accuracy_hi=hi,
        nonentailment=int((~gold).sum()),
        false_support=int((cls & ~gold).sum()),
        false_support_rate=cls[~gold].mean(),
        recall=cls[gold].mean(),
        brier=np.square(p[:, 1] - gold).mean(),
        mean_support=p[:, 1].mean(),
    )


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def logits(host, k, mode="batched"):
    raw = host["results"][k]
    data = raw[OFF]["batched"] if mode == "disabled" else raw[OPT][mode]
    return {r[0]: r[2:] for r in data}


def matched(x, y):
    key = [i for i in x if i in y]
    return np.array([x[k] for k in key]), np.array([y[k] for k in key])


def report(a, b, reuse_labels=False):
    sig = verify(a, b)
    ids = [k for k, _ in sig[OPT, "batched"]]
    if reuse_labels:
        with (OUT / "per_pair.csv").open() as f:
            labels = {int(r["idx"]): bool(int(r["gold_entailment"])) for r in csv.DictReader(f)}
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        data = (
            pq.ParquetFile(pa.BufferReader(public_file("rte")))
            .read(columns=["idx", "label"], use_threads=False)
            .to_pylist()
        )
        assert {r["label"] for r in data} == {0, 1}
        labels = {r["idx"]: r["label"] == 0 for r in data}
    assert set(ids) == set(labels)
    gold = np.asarray([labels[k] for k in ids], dtype=bool)
    trace = [dict(idx=i, gold_entailment=int(labels[i])) for i in ids]
    cross = []
    perf = []
    checks = []
    project = []
    within = []
    order = []
    for k in VARIANTS:
        for mode in ("batched", "single", "wide", "bad_mask", "disabled"):
            x, y = matched(logits(a, k, mode), logits(b, k, mode))
            cross.append(dict(model=k, condition=mode, **shift(x, y)))
    for host, obj in [("local", a), ("remote", b)]:
        for key, r in obj["projection"].items():
            project.append(
                dict(host=host, graph=key, **{k: v for k, v in r.items() if isinstance(v, (int, float))})
            )
        for k in VARIANTS:
            x, y = matched(logits(obj, "fp32"), logits(obj, k))
            perf.append(dict(host=host, model=k, **quality(y, gold)))
            within.append(dict(host=host, model=k, **shift(x, y)))
            order.append(dict(host=host, model=k, **alignment(x, y)))
            p, cls = pred(y)
            for i, r in enumerate(trace):
                r[host + "_" + k + "_p"] = p[i, 1]
                r[host + "_" + k + "_entails"] = int(cls[i])
            for base, other in (
                ("batched", "repeat"),
                ("batched", "single"),
                ("batched", "disabled"),
                ("batched", "wide"),
                ("wide", "bad_mask"),
            ):
                c, d = matched(logits(obj, k, base), logits(obj, k, other))
                checks.append(dict(host=host, model=k, original=base, other=other, **shift(c, d)))
    for file, rows in [
        ("between_hosts.csv", cross),
        ("human_labels.csv", perf),
        ("within_host_fp32.csv", within),
        ("sensitivity.csv", checks),
        ("projection.csv", project),
        ("row_alignment.csv", order),
        ("per_pair.csv", trace),
    ]:
        write_csv(file, rows)
    for r in cross:
        if r["condition"] == "batched":
            print(r)
    for r in perf:
        print(r)
    verdict = {}
    for r in cross:
        if r["condition"] == "batched":
            if r["model"] == "s8":
                verdict["s8_threshold_reached"] = bool(r["flip_rate"] >= 0.10 and r["p_mae"] >= 0.10)
            else:
                verdict[r["model"] + "_stable"] = bool(r["flip_rate"] <= 0.02 and r["p_mae"] <= 0.01)
    (OUT / "decision.json").write_text(json.dumps(verdict, indent=2, sort_keys=True) + "\n")
    names = [
        "local.json.gz",
        "remote.json.gz",
        "between_hosts.csv",
        "human_labels.csv",
        "within_host_fp32.csv",
        "sensitivity.csv",
        "projection.csv",
        "row_alignment.csv",
        "per_pair.csv",
        "decision.json",
    ]
    manifest = {name: digest((OUT / name).read_bytes()) for name in sorted(names)}
    (OUT / "files.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path)
    parser.add_argument("--local", type=Path, default=Path("cache/portability/cpu_probe.json.gz"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.remote:
        a, b = read(args.local), read(args.remote)
        verify(a, b)
        shutil.copyfile(args.local, OUT / "local.json.gz")
        shutil.copyfile(args.remote, OUT / "remote.json.gz")
        report(a, b)
    else:
        report(read(OUT / "local.json.gz"), read(OUT / "remote.json.gz"), reuse_labels=True)
