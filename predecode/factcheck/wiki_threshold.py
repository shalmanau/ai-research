"""Descriptive calibration on held-out questions, using only existing WikiQA model scores."""

from bisect import bisect_right
from collections import Counter
import csv
from fractions import Fraction
import gzip
from itertools import combinations
import json
import math
from pathlib import Path
import random

from batch_common import digest
from channel_report import table
from question_threshold import best, cutoff, evaluate, report

SEED = 261233
REPEATS = 1000
TARGET = Fraction(1, 50)
DIR = Path("wiki_results")
MODES = ("u8", "pair", "minilm")
METRICS = ("issued_without_answer", "correct_issued", "incorrect_choice")
OUT = Path("wiki_threshold.csv")


def pctl(values, p):
    z = sorted(values)
    position = (len(z) - 1) * p
    i, j = math.floor(position), math.ceil(position)
    return z[i] + (z[j] - z[i]) * (position - i)


def read_data():
    raw = DIR / "scores.tsv.gz"
    assert digest(raw.read_bytes()) == json.loads((DIR / "files.json").read_text())[raw.name]
    data = {m: {} for m in MODES}
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t")):
            assert int(r["idx"]) == i
            for m in MODES:
                data[m].setdefault(int(r["query"]), []).append((float(r[m]), int(r["correct"])))
    assert i == 2732
    for m in MODES:
        assert len(data[m]) == 296
    return data


def exact(neg, positive, n):
    """Average over all unordered splits when the cutoff is the largest calibration maximum."""
    scores = sorted((best(rows)[0] for rows in neg), reverse=True)
    total = math.comb(len(scores), n)
    weighted = Counter()
    for rank, t in enumerate(scores, 1):
        ways = math.comb(len(scores) - rank, n - 1)
        if not ways:
            continue
        # The kth ordered maximum is the first calibrator. Strictly higher
        # scores must all be held out, including when several maxima tie.
        fields = evaluate(positive, t)
        weighted["issued_without_answer"] += ways * sum(a > t for a in scores)
        for k in ("correct_issued", "incorrect_choice"):
            weighted[k] += fields[k] * ways
        weighted["ways"] += ways
    assert weighted["ways"] == total
    return {k: weighted[k] / total for k in METRICS}


def small():
    positive = [[(4, 1)], [(3, 0), (2, 1)], [(2, 1), (2, 0)]]
    for values in ((1, 2, 3, 4, 5), (5, 5, 4, 4, 3), (1,) * 5):
        negative = [[(s, 0)] for s in values]
        for n in range(1, len(values)):
            average = exact(negative, positive, n)
            results = []
            for subset in combinations(range(len(values)), n):
                threshold = max(values[i] for i in subset)
                holdout = [row for i, row in enumerate(negative) if i not in subset]
                results.append(evaluate(holdout + positive, threshold))
            for k, v in average.items():
                assert v == sum(q[k] for q in results) / len(results)
    assert cutoff([0.0] * 48, TARGET) == (None, 0)
    assert cutoff([0.0] * 49, TARGET) == (0.0, 1)
    assert evaluate([[(0.0, 1)]], 0)["correct_issued"] == 0
    assert evaluate([[(1.0, 1), (1.0, 0)]], 0)["correct_issued"] == 1
    assert evaluate([[(1.0, 0), (1.0, 1)]], 0)["incorrect_choice"] == 1
    for cal, test in (({0: [(1, 1)]}, None), ({0: [(1, 0)]}, {0: [(1, 1)]})):
        try:
            report(cal, test, TARGET)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid calibration should have been rejected")


def calibration(data, m, negative, positive, splits):
    n = len(negative) // 2
    previous = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"]
    maximum = {q: best(values)[0] for q, values in data.items()}
    choices = {k: sorted(best(data[q])[0] for q in positive if best(data[q])[1] == k) for k in (0, 1)}
    average = exact([data[q] for q in negative], [data[q] for q in positive], n)
    methods = ["question", "candidate", "candidate_matched"]
    if m in previous:
        methods.append("transferred_F")
    observations = {k: [] for k in methods}
    for i, held_in in enumerate(splits):
        chosen = set(held_in)
        remaining = [q for q in negative if q not in chosen]
        assert len(chosen) == len(remaining) == n
        pool = [v for q in held_in for v, _ in data[q]]
        scores = [maximum[q] for q in held_in]
        params = {
            "question": cutoff(scores, TARGET),
            "candidate": cutoff(pool, TARGET),
            "candidate_matched": cutoff(pool, Fraction(1, n + 1)),
        }
        if m in previous:
            params["transferred_F"] = (previous[m]["fpr"]["threshold"], None)
        for key, (t, k) in params.items():
            strict = t if key != "transferred_F" else math.nextafter(t, -math.inf)
            higher = {k: len(v) - bisect_right(v, strict) for k, v in choices.items()}
            row = dict(
                threshold=t,
                issued_without_answer=sum(maximum[q] > strict for q in remaining),
                correct_issued=higher[1],
                incorrect_choice=higher[0],
            )
            if i == 0:
                held = {q: data[q] for q in remaining + positive}
                direct = evaluate(list(held.values()), strict)
                assert all(direct[z] == row[z] for z in METRICS)
                if key == "question":
                    result = report({q: data[q] for q in held_in}, held, TARGET)
                    assert k == result["rank"] == 1 and result["threshold"] == t
                    assert direct == result["test"]
            observations[key].append(row)
    summary = []
    for method, samples in observations.items():
        fields = dict(
            model=m,
            rule=method,
            n_absent_test=n,
            n_answerable=len(positive),
            threshold=samples[0]["threshold"],
            comparison=">=" if method == "transferred_F" else ">",
            splits=len(samples) - 1,
        )
        for metric in METRICS:
            vals = [r[metric] for r in samples[1:]]
            fields[metric] = samples[0][metric]
            fields[metric + "_mean"] = math.fsum(vals) / len(vals)
            fields[metric + "_p05"] = pctl(vals, 0.05)
            fields[metric + "_p95"] = pctl(vals, 0.95)
            fields[metric + "_exact"] = average[metric] if method == "question" else None
        summary.append(fields)
    return summary


def summarize():
    small()
    data = read_data()
    first = data["u8"]
    negative = [q for q, v in first.items() if not any(y for _, y in v)]
    positive = [q for q in first if q not in negative]
    assert len(negative) == 170 and len(positive) == 126
    assert negative == sorted(negative)
    n = 85
    splits = [sorted(negative, key=lambda q: digest(f"wiki-threshold|{q}".encode()))[:n]]
    randomizer = random.Random(SEED)
    splits.extend(randomizer.sample(negative, n) for _ in range(REPEATS))
    result = []
    for mode in MODES:
        result.extend(calibration(data[mode], mode, negative, positive, splits))
    return table(result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = summarize()
    if args.write:
        OUT.write_bytes(output)
    assert OUT.read_bytes() == output
    print("Verified exact combinatorial expectations, the fixed split and 1000 repeated WikiQA splits.")
