"""Fix one cutoff per graph using F scores before the AMD transfer experiment."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from batch_common import digest

INPUT = Path("batch_results/scores.tsv.gz")
RULES = Path("fixed_thresholds.json")
COLUMNS = {"u8": "u8_A", "pair": "activation_only"}
POLICIES = ("default", "accuracy", "fpr")


def schedule():
    phases = [[], []]
    for i in range(16):
        order = sorted(range(8), key=lambda j: digest(f"fixed|{i}|{j}".encode()))
        for j, k in enumerate(order):
            phases[j // 4].append(8 * i + k)
    return phases[0] + phases[1]


def counts(z, y, t):
    assert len(z) == len(y) and all(v in (0, 1) for v in y)
    positive = sum(y)
    tp = sum(int(a >= t and b) for a, b in zip(z, y, strict=True))
    fp = sum(int(a >= t and not b) for a, b in zip(z, y, strict=True))
    return dict(
        threshold=t,
        n=len(z),
        positive=positive,
        correct=tp + (len(z) - positive - fp),
        false_positive=fp,
        false_negative=positive - tp,
    )


def choose(z, y):
    assert len(z) == len(y) and all(math.isfinite(x) for x in z)
    levels = set(z)
    above = math.nextafter(max(z), math.inf)
    options = [counts(z, y, v) for v in sorted(levels | {0.0, above})]
    accuracy = min(
        options, key=lambda s: (-s["correct"], s["false_positive"], abs(s["threshold"]), s["threshold"])
    )
    budget = (len(y) - sum(y)) * 2 // 100
    allowed = [c for c in options if c["threshold"] in levels and c["false_positive"] <= budget]
    strict = allowed[0] if allowed else counts(z, y, above)
    return dict(default=counts(z, y, 0.0), accuracy=accuracy, fpr=strict)


def specification():
    for line in Path("fixed_plan.sha256").read_text().splitlines():
        sha, name = line.split()
        assert digest(Path(name).read_bytes()) == sha
    expected = json.loads(Path("batch_results/files.json").read_text())[INPUT.name]
    assert digest(INPUT.read_bytes()) == expected
    with gzip.open(INPUT, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    y = [int(r["positive"]) for r in rows]
    assert len(y) == 1024 and sum(y) == 529
    return dict(
        calibration_sha256=expected,
        plan_sha256=digest(Path("fixed_plan.sha256").read_bytes()),
        groups=[53, 59],
        columns=COLUMNS,
        cutoffs={m: choose([float(r[k]) for r in rows], y) for m, k in COLUMNS.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="write new thresholds if missing")
    args = parser.parse_args()
    result = specification()
    text = json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if args.freeze and not RULES.exists():
        with RULES.open("x") as f:
            f.write(text)
    assert RULES.read_text() == text
    print("Fixed calibration thresholds verified.")


if __name__ == "__main__":
    main()
