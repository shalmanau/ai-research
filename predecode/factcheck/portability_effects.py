"""Supplementary paired loss and recovery counts. No model or label selection."""

import csv
from pathlib import Path
import numpy as np

OUT = Path("portability")


def table(filename):
    with (OUT / filename).open(encoding="utf-8") as f:
        return {int(r["idx"]): r for r in csv.DictReader(f)}


def comparison(before, after, metric, p, q):
    rng = np.random.default_rng(20261227)
    n = len(p)
    assert n == len(q)
    d = q.astype(int) - p.astype(int)
    lo, hi = np.percentile(d[rng.integers(0, n, (2000, n))].mean(1), [2.5, 97.5])
    return dict(
        before=before,
        after=after,
        metric=metric,
        n=n,
        before_count=int(p.sum()),
        after_count=int(q.sum()),
        zero_to_one=int((d == 1).sum()),
        one_to_zero=int((d == -1).sum()),
        delta=d.mean(),
        lo95=lo,
        hi95=hi,
    )


def main():
    primary, extra = table("per_pair.csv"), table("precision_per_pair.csv")
    assert set(primary) == set(extra) and len(primary) == 277
    ids = sorted(primary)
    assert all(primary[k]["gold_entailment"] == extra[k]["gold_entailment"] for k in ids)
    truth = np.array([bool(int(primary[k]["gold_entailment"])) for k in ids])
    values = {}
    hosts = ["local", "remote"]
    variants = ["s8", "u8", "fp32", "precision"]
    for k in variants:
        for host in hosts:
            rows = extra if k == "precision" else primary
            col = host + ("" if k == "precision" else "_" + k) + "_entails"
            values[host + "_" + k] = np.array([bool(int(rows[i][col])) for i in ids])
    pairs = [("local_" + k, "remote_" + k) for k in variants]
    pairs.extend((h + "_s8", h + "_precision") for h in hosts)
    result = []
    for a, b in pairs:
        x, y = values[a], values[b]
        result.extend(
            [
                comparison(a, b, "accuracy", x == truth, y == truth),
                comparison(a, b, "false_support", x[~truth], y[~truth]),
                comparison(a, b, "missed_support", ~x[truth], ~y[truth]),
            ]
        )
    with Path("quality_changes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=result[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(result)
    descriptive = []
    for k in variants:
        for host in hosts:
            rows = extra if k == "precision" else primary
            col = host + ("" if k == "precision" else "_" + k) + "_p"
            risk = np.array([float(rows[i][col]) for i in ids])
            scores = risk[~truth]
            descriptive.append(
                dict(
                    host=host,
                    mode=k,
                    n_negative=len(scores),
                    negative_mean=scores.mean(),
                    negative_min=scores.min(),
                    negative_max=scores.max(),
                    negative_above_090=int((scores > 0.90).sum()),
                )
            )
    with Path("confidence.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=descriptive[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(descriptive)
    print("Paired changes recorded", len(result))


if __name__ == "__main__":
    main()
