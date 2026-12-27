"""Recalculate the AMD threshold transfer and errors using the standard library."""

import csv
import gzip
import json
import math
from pathlib import Path
from batch_common import digest, probability
from batch_audit import near
from fixed_rules import schedule

OUT = Path("fixed_results")


def rows(name):
    if name.endswith(".tsv.gz"):
        with gzip.open(OUT / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def thresholds(z, truth):
    # Independent sweep over equal-score groups. Check the tie rule and constraint.
    neg = truth.count(0)
    fp = tp = 0
    above = math.nextafter(max(z), math.inf)
    levels = {above: (neg, 0)}
    support = sorted(zip(z, truth), reverse=True)
    for i, (v, gold) in enumerate(support):
        fp += 1 - gold
        tp += gold
        if i + 1 == len(z) or support[i + 1][0] != v:
            levels[v] = (tp + neg - fp, fp)
    safe = min(t for t, (_, errors) in levels.items() if errors <= neg * 2 // 100)
    levels[0.0] = (
        sum(int((v >= 0) == bool(t)) for v, t in support),
        sum(int(v >= 0 and not t) for v, t in support),
    )
    optimum = min(levels, key=lambda t: (-levels[t][0], levels[t][1], abs(t), t))
    return dict(default=0.0, accuracy=optimum, fpr=safe)


def average_rank(z, truth):
    pos = [v for v, y in zip(z, truth, strict=True) if y]
    neg = [v for v, y in zip(z, truth, strict=True) if not y]
    return sum(int(a > b) + 0.5 * int(a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def main():
    for path in ("fixed_code.sha256", "fixed_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    for name, value in json.loads((OUT / "files.json").read_text()).items():
        assert value == digest((OUT / name).read_bytes())
    data = json.loads(gzip.decompress((OUT / "raw.json.gz").read_bytes()))
    g = json.loads(gzip.decompress(Path("quant_results/raw.json.gz").read_bytes()))
    assert data["rows"] == g["test"]["rows"] and data["layout"] == g["test"]["layouts"]["A"]
    assert data["groups"] == [g["groups"][i] for i in [53, 59]]
    size = 64 if data["restricted"] else 128
    assert data["packets"] == schedule()[:size]
    assert data["row_indices"] == [8 * j + i for j in data["packets"] for i in range(8)]
    scores = rows("scores.tsv.gz")
    n = len(scores)
    assert n == 8 * size
    y = [int(t["positive"]) for t in scores]
    z = {m: [float(t[m]) for t in scores] for m in ("u8", "pair")}
    with gzip.open("quant_results/labels.tsv.gz", "rt", encoding="utf-8") as f:
        labels = {r["idx"]: int(r["positive"]) for r in csv.DictReader(f, delimiter="\t")}
    assert [r["idx"] for r in scores] == [str(data["rows"]["ids"][i]) for i in sorted(data["row_indices"])]
    assert [labels[t["idx"]] for t in scores] == y
    for m in z:
        aligned = sorted(zip(data["row_indices"], data["profiles"][m]["values"], strict=True))
        assert [x for i, x in aligned] == z[m]
    with gzip.open("batch_results/scores.tsv.gz", "rt", encoding="utf-8") as f:
        fit = list(csv.DictReader(f, delimiter="\t"))
    assert not {r["idx"] for r in fit} & {r["idx"] for r in scores}
    rules = json.loads(Path("fixed_thresholds.json").read_text())
    cuts = {}
    areas = {}
    for m, k in rules["columns"].items():
        cuts[m] = thresholds([float(r[k]) for r in fit], [int(r["positive"]) for r in fit])
        assert all(t == rules["cutoffs"][m][policy]["threshold"] for policy, t in cuts[m].items())
        cuts[m]["optimistic_on_test"] = thresholds(z[m], y)["accuracy"]
        areas[m] = average_rank(z[m], y)
    decisions = {}
    measures = {}
    for r in rows("metrics.csv"):
        key = r["model"], r["policy"]
        m, policy = key
        t = cuts[m][policy]
        predicted = [int(x >= t) for x in z[m]]
        decisions[key] = predicted
        tp = sum(a * b for a, b in zip(predicted, y, strict=True))
        fp = sum(predicted) - tp
        fn = sum(y) - tp
        near(
            r,
            threshold=t,
            n=n,
            correct=n - fp - fn,
            false_positive=fp,
            false_negative=fn,
            accuracy=(n - fp - fn) / n,
            fpr=fp / (n - sum(y)),
            sensitivity=tp / sum(y),
            positive_predictions=sum(predicted),
            auroc=areas[m],
        )
        measures[key] = r
    assert len(measures) == 8
    for r in rows("errors_by_type.csv"):
        first = decisions["u8", r["policy"]]
        last = decisions["pair", r["policy"]]
        new = [i for i in range(n) if first[i] == y[i] and y[i] != last[i]]
        fixed = [i for i in range(n) if first[i] != y[i] and y[i] == last[i]]
        near(
            r,
            new_errors=len(new),
            fixed=len(fixed),
            new_false_positive=sum(last[i] for i in new),
            new_false_negative=sum(y[i] for i in new),
            fixed_false_positive=sum(first[i] for i in fixed),
            fixed_false_negative=sum(y[i] for i in fixed),
        )
    differences = {}
    for r in rows("quality_differences.csv"):
        policy, metric = r["policy"], r["outcome"]
        near(r, delta=float(measures["pair", policy][metric]) - float(measures["u8", policy][metric]))
        differences[policy, metric] = r
    for t in rows("across_hosts.csv"):
        other = g["test"]["results"][t["remote"]]
        local = data["profiles"][t["local"]]
        assert str(local["model_sha256"] == other["model_sha256"]) == t["matching_graph_bytes"]
        points = [(x, other["values"][i]) for i, x in zip(data["row_indices"], local["values"], strict=True)]
        near(
            t,
            n=n,
            changes=sum((u >= 0) != (v >= 0) for u, v in points),
            max_abs_logit_change=max(abs(u - v) for u, v in points),
            score_mae=math.fsum(abs(probability(u) - probability(v)) for u, v in points) / n,
        )
    decision = json.loads((OUT / "decision.json").read_text())
    a = differences["accuracy", "accuracy"]
    b = differences["fpr", "sensitivity"]
    assert decision["H1_accuracy"] == (float(a["delta"]) >= 0.03 and float(a["lo975"]) > 0)
    assert decision["H2_sensitivity"] == (
        float(b["delta"]) >= 0.05
        and float(b["lo975"]) > 0
        and float(measures["pair", "fpr"]["fpr"]) <= 0.03
        and float(differences["fpr", "fpr"]["delta"]) <= 0.01
    )
    print("Verified", n, "transferred rows, frozen cutoffs, both AUROCs and the two gate decisions.")


if __name__ == "__main__":
    main()
