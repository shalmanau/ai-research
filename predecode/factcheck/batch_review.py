"""Measure label-free disagreement bounds and matched-budget review using the stored F logits."""

import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np
from batch_common import digest, probability
from batch_report import SEED, BOOT

OUT = Path("batch_results")
MODES = ("u8", "both", "fp32")
METHODS = ("changed", "low_margin", "mean_score")


def read():
    for line in Path("batch_review_plan.sha256").read_text().splitlines():
        sha, name = line.split()
        assert sha == digest(Path(name).read_bytes())
    for name, value in json.loads((OUT / "files.json").read_text()).items():
        assert value == digest((OUT / name).read_bytes())
    with gzip.open(OUT / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    assert len(rows) == len({r["idx"] for r in rows}) == 1024
    assert all(int(r["block"]) == i // 64 for i, r in enumerate(rows))
    return rows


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


def measure(mode, rows):
    truth = np.array([int(r["positive"]) for r in rows], bool)
    z = np.array([[float(r[mode + "_" + s]) for s in ("A", "B")] for r in rows])
    pred = z >= 0
    p = np.asarray([[probability(a), probability(b)] for a, b in z])
    changed = pred[:, 0] != pred[:, 1]
    wrong = pred != truth[:, None]
    count = int(changed.sum())
    lower = count / (2 * len(rows))
    assert np.all(wrong[changed].sum(1) == 1) and float(wrong.mean()) >= lower
    confident = np.maximum(p, 1 - p).min(1) >= 0.90
    bounds = dict(
        mode=mode,
        n=len(rows),
        changed=count,
        blocks_with_changes=int(changed.reshape(-1, 64).any(1).sum()),
        fixed_error_a=int(wrong[:, 0].sum()),
        fixed_error_b=int(wrong[:, 1].sum()),
        uniform_error_lower_bound=lower,
        observed_mean_error=float(wrong.mean()),
        agreement_errors=int(wrong[~changed, 0].sum()),
        both_confident=int(confident.sum()),
        confident_switches=int((changed & confident).sum()),
    )
    return dict(bounds=bounds, z=z, p=p, changed=changed, wrong=wrong)


def queues(data, index):
    flags = data["changed"]
    output = {m: np.zeros((len(index), 2), bool) for m in METHODS}
    output["changed"][:] = flags[:, None]
    costs = {
        "low_margin": abs(data["z"]),
        "mean_score": np.repeat(abs(data["p"].mean(1, keepdims=True) - 0.5), 2, axis=1),
    }
    for start in range(0, len(index), 64):
        block = range(start, start + 64)
        n = int(flags[start : start + 64].sum())
        for m, cost in costs.items():
            for j in (0, 1):
                top = sorted(block, key=lambda i: (cost[i, j], index[i]))[:n]
                output[m][top, j] = True
    return output


def summary(data, masks):
    hit = {m: (mask & data["wrong"]).reshape(-1, 64, 2).sum(1) for m, mask in masks.items()}
    quota = masks["changed"][:, 0].reshape(-1, 64).sum(1)
    assert all(np.all(mask.reshape(-1, 64, 2).sum(1) == quota[:, None]) for mask in masks.values())
    assert np.all(hit["changed"].sum(1) == quota)
    k = len(quota)
    n = int(quota.sum())
    blocks = [
        dict(
            block=i,
            k=int(quota[i]),
            **{m + "_" + s: int(hit[m][i, j]) for m in METHODS for j, s in enumerate(("A", "B"))}
        )
        for i in range(k)
    ]
    totals = []
    for m in METHODS:
        for j, s in enumerate(("A", "B", "uniform")):
            t = hit[m][:, j] if j < 2 else hit[m].mean(1)
            errors = data["wrong"][:, j] if j < 2 else data["wrong"].mean(1)
            total = float(errors.sum())
            found = float(t.sum())
            totals.append(
                dict(
                    method=m,
                    layout=s,
                    n=len(data["changed"]),
                    review=n,
                    errors=total,
                    reviewed_errors=found,
                    precision=found / n if n else None,
                    recall=found / total if total else None,
                    conditional_error_outside=(
                        (total - found) / (len(data["changed"]) - n) if len(data["changed"]) > n else None
                    ),
                )
            )
    draws = np.random.default_rng(SEED).integers(0, k, (BOOT, k))
    denominator = quota[draws].sum(1)
    differences = []
    passes = []
    for m in METHODS[1:]:
        gained = (hit["changed"] - hit[m]).mean(1)
        delta = float(gained.sum() / n) if n else None
        lo = hi = None
        if denominator.min() > 0:
            samples = gained[draws].sum(1) / denominator
            lo, hi = [float(x) for x in np.percentile(samples, [1.25, 98.75])]
        passes.append(delta is not None and delta >= 0.05 and lo is not None and lo > 0)
        differences.append(
            dict(
                method="changed",
                reference=m,
                review=n,
                extra_errors=float(gained.sum()),
                delta=delta,
                lo975=lo,
                hi975=hi,
                empty_resamples=int((denominator == 0).sum()),
            )
        )
    verdict = dict(
        F3_review_advantage=all(passes),
        review=n,
        n=len(data["changed"]),
        bootstrap=BOOT,
        block=64,
        seed=SEED,
        empty_resamples=int((denominator == 0).sum()),
    )
    return blocks, totals, differences, verdict


def main():
    rows = read()
    results = {m: measure(m, rows) for m in MODES}
    data = results["u8"]
    ids = [int(r["idx"]) for r in rows]
    masks = queues(data, ids)
    blocks, totals, diffs, decision = summary(data, masks)
    selected = [
        dict(
            idx=idx,
            block=i // 64,
            **{m + "_" + s: int(masks[m][i, j]) for m in METHODS for j, s in enumerate(("A", "B"))}
        )
        for i, idx in enumerate(ids)
    ]
    outputs = {
        "bounds.csv": [r["bounds"] for r in results.values()],
        "review_blocks.csv": blocks,
        "queue.csv": totals,
        "queue_differences.csv": diffs,
        "review_selection.tsv.gz": selected,
    }
    for path, items in outputs.items():
        table(path, items)
    (OUT / "review_decision.json").write_text(
        json.dumps(decision, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    record = {
        name: digest((OUT / name).read_bytes())
        for name in [*outputs, "review_decision.json", "scores.tsv.gz"]
    }
    (OUT / "review_files.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    print("Review decision", decision)


if __name__ == "__main__":
    main()
