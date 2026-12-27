"""Exploratory transfer of WikiQA cutoffs between distinct question sets in E and I."""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path
import random

from batch_common import digest
from channel_report import read, save, table
from question_threshold import cutoff
from wiki_threshold import pctl, read_data

FP32 = "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a"
TARGET = Fraction(1, 50)
METHODS = ("maximum", "log_mass", "runner_up", "candidate", "candidate_matched")
SEED = 261234
REPEATS = 5000


def score(logits):
    """Input is one list of finite candidate logits in any order. The zero option is always present."""
    if not logits or not all(math.isfinite(x) for x in logits):
        raise ValueError("supply at least one finite logit")
    top, *others = sorted(logits, reverse=True)
    rivals = [0.0, *others]
    second = max(rivals)
    denominator = second + math.log(math.fsum(math.exp(z - second) for z in rivals))
    return dict(
        maximum=top,
        log_mass=top - denominator,
        runner_up=top - second,
        candidate=top,
        candidate_matched=top,
    )


def tune():
    validation = read_data()["minilm"]
    profile = read(Path("wiki_results/raw.json.gz"))["trials"]["minilm"]
    assert profile["profile"]["model_sha256"] == FP32
    assert profile["inputs"]["truncated"] == 0
    assert json.loads(Path("wiki_results/decision.json").read_text())["overlap"]["wiki"]["questions"] == 0
    absent = [v for v in validation.values() if not any(y for _, y in v)]
    params = {}
    assert len(absent) == 170
    individual = [z for candidates in absent for z, _ in candidates]
    assert len(individual) == 1603
    summary = [score([z for z, _ in group]) for group in absent]
    for m in METHODS:
        target = TARGET if m != "candidate_matched" else Fraction(3, 171)
        candidates = individual if m.startswith("candidate") else [r[m] for r in summary]
        threshold, k = cutoff(candidates, target)
        assert k > 0 and (m.startswith("candidate") or k == 3)
        params[m] = dict(
            threshold=threshold,
            rank=k,
            n_cal=len(candidates),
            cal_issued=sum(r[m] > threshold for r in summary),
        )
    return params


def test():
    folder = Path("multi_results")
    for name, expected in json.loads((folder / "files.json").read_text()).items():
        assert digest((folder / name).read_bytes()) == expected
    raw = read(folder / "raw.json.gz")["models"]["wiki_minilm"]
    assert raw["metadata"]["files"]["fp32"]["sha256"] == FP32
    assert raw["metadata"]["inputs"]["n_truncated"] == 0
    with gzip.open(folder / "labels.tsv.gz", "rt", encoding="utf-8") as f:
        labels = {
            int(r["idx"]): (r["group"], int(r["label"]))
            for r in csv.DictReader(f, delimiter="\t")
            if r["task"] == "wiki"
        }
    with gzip.open(folder / "ranked_questions.tsv.gz", "rt", encoding="utf-8") as f:
        expected = {
            r["question_hash"]: r
            for r in csv.DictReader(f, delimiter="\t")
            if r["model"] == "wiki_minilm"
        }
    groups = defaultdict(list)
    result = raw["results"]["fp32"]
    assert len(labels) == len(result["ids"]) == len(set(result["ids"])) == 6165
    for i, (z,) in zip(result["ids"], result["values"], strict=True):
        group, y = labels[i]
        groups[group].append((i, z, y))
    assert set(groups) == set(expected) and len(groups) == 633
    rows = []
    for group in sorted(groups):
        cases = sorted(groups[group])
        i, z, y = max(cases, key=lambda r: r[1])
        possible = int(any(t for _, _, t in cases))
        check = expected[group]
        assert int(check["fp32_top_idx"]) == i and int(check["eligible"]) == possible
        assert int(float(check["fp32_rr"]) == 1) == y
        rows.append(
            dict(
                question_hash=group,
                n=len(cases),
                top_idx=i,
                possible=possible,
                top_correct=y,
                **score([v for _, v, _ in cases])
            )
        )
    assert sum(r["possible"] for r in rows) == 243 and sum(r["top_correct"] for r in rows) == 176
    return rows


def metrics(rows, params):
    outcome = []
    for m in METHODS:
        t = params[m]["threshold"]
        for r in rows:
            r["issue_" + m] = int(r[m] > t)
        accepted = [r for r in rows if r["issue_" + m]]
        right = sum(r["top_correct"] for r in accepted)
        absent = sum(1 - r["possible"] for r in accepted)
        incorrect = len(accepted) - absent - right
        outcome.append(
            dict(
                method=m,
                **params[m],
                correct=right,
                incorrect_choice=incorrect,
                no_answer_issued=absent,
                withheld_answerable=243 - right - incorrect,
                issued=len(accepted),
                correct_rate=right / 243,
                false_issue_rate=absent / 390,
                precision=right / len(accepted) if accepted else None
            )
        )
    return outcome


def contrasts(rows):
    # Draw once per stratum, reuse the resampled question indices in all comparisons.
    pairs = [
        ("log_mass", "maximum"),
        ("log_mass", "runner_up"),
        ("maximum", "candidate"),
        ("maximum", "candidate_matched"),
    ]
    result = []
    rng = random.Random(SEED)
    for possible, label in ((1, "correct_rate"), (0, "false_issue_rate")):
        selected = [r for r in rows if r["possible"] == possible]
        n = len(selected)

        def value(r, m):
            return r["issue_" + m] * (r["top_correct"] if possible else 1)

        patterns = Counter(tuple(value(r, m) - value(r, b) for m, b in pairs) for r in selected)
        design = list(patterns)
        weights = list(patterns.values())
        simulations = [[] for _ in pairs]
        for _ in range(REPEATS):
            sample = Counter(rng.choices(design, weights=weights, k=n))
            for j in range(len(pairs)):
                delta = sum(k[j] * c for k, c in sample.items()) / n
                simulations[j].append(delta)
        for j, (m, b) in enumerate(pairs):
            count = Counter({v: sum(c for k, c in patterns.items() if k[j] == v) for v in (-1, 0, 1)})
            result.append(
                dict(
                    method=m,
                    reference=b,
                    metric=label,
                    n=n,
                    added=count[1],
                    lost=count[-1],
                    delta=(count[1] - count[-1]) / n,
                    lo975=pctl(simulations[j], 0.0125),
                    hi975=pctl(simulations[j], 0.9875),
                )
            )
    return result


def generate():
    for path in ("question_transfer_plan.sha256", "wiki_threshold_code.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    assert score([2.0])["log_mass"] == 2
    assert math.isclose(score([0, 0])["log_mass"], -math.log(2))
    assert math.isclose(score([1000, 1000])["log_mass"], 0)
    params = tune()
    rows = test()
    summary = metrics(rows, params)
    diff = contrasts(rows)
    checks = {r["method"]: r for r in summary}
    for r in diff:
        assert math.isclose(
            checks[r["method"]][r["metric"]] - checks[r["reference"]][r["metric"]],
            r["delta"],
            abs_tol=1.0e-14,
        )
    main = (
        diff[0]["delta"] >= 0.05
        and diff[0]["lo975"] > 0
        and checks["log_mass"]["false_issue_rate"] <= 0.02
    )
    control = main and diff[1]["lo975"] > 0
    decision = dict(
        practical=main, beats_runner_up=control, bootstrap=REPEATS, seed=SEED, exploratory=True
    )
    return {
        "question_transfer.csv": table(summary),
        "question_differences.csv": table(diff),
        "question_transfer.tsv.gz": table(rows, True),
        "question_transfer.json": save(decision),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    outputs = generate()
    for name, data in outputs.items():
        path = Path(name)
        if args.write:
            path.write_bytes(data)
        assert path.read_bytes() == data
    print("Verified WikiQA cutoff transfer.", json.loads(outputs["question_transfer.json"]))
