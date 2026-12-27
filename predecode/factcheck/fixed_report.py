"""Audit threshold transfer to G on a separate CPU with exactly matched packets."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import shutil
import numpy as np
from batch_common import digest, probability
from fixed_rules import COLUMNS, POLICIES, RULES, choose, counts, schedule
from error_paths import transitions
from cpu_quant import PINS, BUNDLE

OUT = Path("fixed_results")
G = Path("quant_results")
BOOT = 5000
SEED = 261230


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def table(name, rows):
    tmp = io.StringIO()
    compressed = name.endswith(".tsv.gz")
    w = csv.DictWriter(tmp, fieldnames=rows[0], delimiter="\t" if compressed else ",", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = tmp.getvalue().encode()
    if compressed:
        b = gzip.compress(b, compresslevel=5, mtime=0)
    (OUT / name).write_bytes(b)


def check(d, g):
    for path in ("fixed_code.sha256", "fixed_plan.sha256", "quant_code.sha256", "quant_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    for name, value in json.loads((G / "files.json").read_text()).items():
        assert value == digest((G / name).read_bytes())
    host = d["host"]
    assert all(host["versions"][k] == v for k, v in PINS.items())
    assert all(host["hashes"][k] == v[0] for k, v in BUNDLE.items())
    assert host["ort_build"] == g["host"]["ort_build"]
    assert d["rows"] == g["test"]["rows"]
    assert d["layout"] == g["test"]["layouts"]["A"]
    assert d["groups"] == [g["groups"][i] for i in [53, 59]]
    with Path("batch_results/projection_screen.csv").open() as f:
        selected = [r["name"] + "_quant" for r in csv.DictReader(f) if r["selected"] == "True"]
    assert selected == [s["products"][0] for s in d["groups"]]
    size = 64 if d["restricted"] else 128
    assert d["packets"] == schedule()[:size]
    order = d["row_indices"]
    assert order == [8 * j + i for j in d["packets"] for i in range(8)]
    assert all(len(p["values"]) == size * 8 and p["repeat_max"] == 0 for p in d["profiles"].values())
    assert all(np.isfinite(p["values"]).all() for p in d["profiles"].values())
    assert d["profiles"]["u8"]["model_sha256"] == g["test"]["results"]["u8"]["model_sha256"]
    print("Verified", len(order), "paired rows, full A tensor hash, projections and frozen thresholds.")


def auc(z, y):
    # Probability that a randomly chosen positive outranks a negative.
    pos = np.array(z)[np.asarray(y, dtype=bool)]
    neg = np.sort(np.array(z)[~np.asarray(y, dtype=bool)])
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return float((lo + hi).mean() / (2 * len(neg)))


def interval(delta, eligible, draws):
    num = (delta * eligible).reshape(16, -1).sum(1)
    den = eligible.reshape(16, -1).sum(1)
    assert np.min(den[draws].sum(1)) > 0
    means = num[draws].sum(1) / den[draws].sum(1)
    lo, hi, lo2, hi2 = np.percentile(means, [2.5, 97.5, 1.25, 98.75])
    return dict(
        delta=float(num.sum() / den.sum()), lo95=float(lo), hi95=float(hi), lo975=float(lo2), hi975=float(hi2)
    )


def collect(d, g):
    rules = json.loads(RULES.read_text())
    with gzip.open(G / "labels.tsv.gz", "rt", encoding="utf-8") as f:
        all_labels = list(csv.DictReader(f, delimiter="\t"))
    assert [int(r["idx"]) for r in all_labels] == d["rows"]["ids"]
    ids = sorted(d["row_indices"])
    n = len(ids)
    array = {m: dict(zip(d["row_indices"], r["values"], strict=True)) for m, r in d["profiles"].items()}
    z = {m: [a[i] for i in ids] for m, a in array.items()}
    y = [int(all_labels[i]["positive"]) for i in ids]
    target = np.asarray(y, dtype=bool)
    trace = [
        dict(idx=d["rows"]["ids"][i], pos=i, block=i // 64, positive=y[j], u8=z["u8"][j], pair=z["pair"][j])
        for j, i in enumerate(ids)
    ]
    table("scores.tsv.gz", trace)
    metrics = {}
    predicted = {}
    for m in COLUMNS:
        profile = d["profiles"][m]
        opt = choose(z[m], y)["accuracy"]
        for policy in (*POLICIES, "optimistic_on_test"):
            threshold = (
                opt["threshold"]
                if policy == "optimistic_on_test"
                else rules["cutoffs"][m][policy]["threshold"]
            )
            item = counts(z[m], y, threshold)
            pred = np.asarray(z[m]) >= threshold
            predicted[m, policy] = pred
            tp = int((pred & target).sum())
            metrics[m, policy] = dict(
                model=m,
                policy=policy,
                **item,
                accuracy=item["correct"] / n,
                sensitivity=tp / sum(y),
                fpr=item["false_positive"] / (n - sum(y)),
                positive_predictions=int(pred.sum()),
                precision=tp / int(pred.sum()) if pred.sum() else None,
                auroc=auc(z[m], y),
                size_bytes=profile["bytes"],
                cpu_ms=1000 * profile["run_cpu"] / n,
                create_cpu=profile["create_cpu"],
                model_sha256=profile["model_sha256"]
            )
    table("metrics.csv", list(metrics.values()))
    comparisons = []
    shifts = []
    draw = np.random.default_rng(SEED).integers(0, 16, (BOOT, 16))
    by_key = {}
    for policy in POLICIES:
        first = predicted["u8", policy]
        last = predicted["pair", policy]
        shifts.append(
            dict(policy=policy, **transitions(y, first.astype(int).tolist(), last.astype(int).tolist()))
        )
        for outcome, eligible, delta in (
            ("accuracy", np.ones(n, bool), (last == target).astype(int) - (first == target).astype(int)),
            ("sensitivity", target, last.astype(int) - first.astype(int)),
            ("fpr", ~target, last.astype(int) - first.astype(int)),
        ):
            record = interval(delta, eligible, draw)
            comparisons.append(dict(policy=policy, outcome=outcome, **record))
            by_key[policy, outcome] = record
    table("quality_differences.csv", comparisons)
    table("errors_by_type.csv", shifts)
    host = []
    comparisons = {"u8": "u8"}
    for m, r in g["test"]["results"].items():
        if sorted(r["indices"]) == [53, 59]:
            comparisons[m] = "pair"
    for other, m in comparisons.items():
        remote = g["test"]["results"][other]
        logits = [remote["values"][i] for i in ids]
        x = np.asarray(z[m])
        t = np.asarray(logits)
        host.append(
            dict(
                local=m,
                remote=other,
                n=n,
                matching_graph_bytes=d["profiles"][m]["model_sha256"] == remote["model_sha256"],
                changes=int(((x >= 0) != (t >= 0)).sum()),
                max_abs_logit_change=float(abs(x - t).max()),
                score_mae=float(
                    np.mean([abs(probability(a) - probability(b)) for a, b in zip(z[m], logits, strict=True)])
                ),
            )
        )
    table("across_hosts.csv", host)
    a = by_key["accuracy", "accuracy"]
    b = by_key["fpr", "sensitivity"]
    rule1 = a["delta"] >= 0.03 and a["lo975"] > 0
    rule2 = (
        b["delta"] >= 0.05
        and b["lo975"] > 0
        and metrics["pair", "fpr"]["fpr"] <= 0.03
        and by_key["fpr", "fpr"]["delta"] <= 0.01
    )
    decision = dict(
        H1_accuracy=bool(rule1),
        H2_sensitivity=bool(rule2),
        n=n,
        positive=sum(y),
        restricted=d["restricted"],
        bootstrap=BOOT,
        block_count=16,
        seed=SEED,
        elapsed=d["elapsed"],
        peak_MiB=d["peak_MiB"],
        input_hash=d["layout"]["feed_sha256"],
        tested_packet_count=len(d["packets"]),
    )
    save("decision.json", decision)
    files = [
        "raw.json.gz",
        "scores.tsv.gz",
        "metrics.csv",
        "quality_differences.csv",
        "errors_by_type.csv",
        "across_hosts.csv",
        "decision.json",
    ]
    save("files.json", {name: digest((OUT / name).read_bytes()) for name in files})
    print("Fixed comparison", decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="path to the local unlabelled measurement")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.capture:
        for name, value in json.loads((OUT / "files.json").read_text()).items():
            assert digest((OUT / name).read_bytes()) == value
    d = read(args.capture or OUT / "raw.json.gz")
    g = read(G / "raw.json.gz")
    check(d, g)
    if args.capture:
        shutil.copyfile(args.capture, OUT / "raw.json.gz")
    collect(d, g)


if __name__ == "__main__":
    main()
