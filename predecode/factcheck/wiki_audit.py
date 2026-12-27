"""Recompute WikiQA question choices and transitions from the released numbers. Standard library only."""

import csv
import gzip
import json
import math
from pathlib import Path
from wiki_common import OUTPUT, check_files, digest, MODES, VALIDATION


def rows(name):
    if name.endswith(".gz"):
        with gzip.open(OUTPUT / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with (OUTPUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric(d, **fields):
    for k, target in fields.items():
        assert math.isclose(float(d[k]), target, abs_tol=1e-12, rel_tol=1e-12), (k, d[k], target)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    check_files("wiki_code.sha256", "wiki_plan.sha256", "fixed_local.sha256")
    for item, sha in json.loads((OUTPUT / "files.json").read_text()).items():
        assert sha == digest((OUTPUT / item).read_bytes())
    data = json.loads(gzip.decompress((OUTPUT / "raw.json.gz").read_bytes()))
    assert data["common"]["validation_sha256"] == VALIDATION[1]
    modes = data["modes"]
    assert tuple(modes) == MODES[: len(modes)] and len(modes) >= 2
    for m in set(modes) - {"minilm"}:
        assert data["trials"][m]["inputs"] == data["trials"]["u8"]["inputs"]
    g = data["common"]["groups"]
    assert len(g) == 296 and sorted(i for group in g for i in group) == list(range(2733))
    y = [int(r["answer"]) for r in rows("labels.tsv.gz")]
    assert len(y) == 2733 and set(y) == {0, 1}
    ids = {i: j for j, group in enumerate(g) for i in group}
    scores = rows("scores.tsv.gz")
    assert len(scores) == len(y)
    for i, r in enumerate(scores):
        numeric(
            r,
            idx=i,
            query=ids[i],
            correct=y[i],
            **{m: data["trials"][m]["profile"]["logits"][i] for m in modes},
        )
    queries = {(q["mode"], int(q["query"])): q for q in rows("queries.tsv.gz")}
    assert len(queries) == len(modes) * 296
    policies = {(r["mode"], r["policy"]): r for r in rows("policies.csv")}
    metrics = {r["mode"]: r for r in rows("metrics.csv")}
    eligible = {j for j, group in enumerate(g) if any(y[i] for i in group)}
    thresholds = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"]
    states = {}
    for m in modes:
        z = [float(r[m]) for r in scores]
        top = {j: max(group, key=lambda i: (z[i], -i)) for j, group in enumerate(g)}
        right = {j for j, v in top.items() if y[v]}
        rr = []
        position = {}
        for j, group in enumerate(g):
            score = z[top[j]]
            position[j] = 1 + sum((z[top[i]], -g[i][0]) > (score, -group[0]) for i in top)
            first = 0
            if j in eligible:
                best = max((z[i], -i) for i in group if y[i])
                first = 1 + sum((z[k], -k) > best for k in group)
                rr.append(1 / first)
            numeric(
                queries[m, j],
                first_index=group[0],
                n_candidates=len(group),
                answerable=j in eligible,
                first_correct_rank=first,
                top_index=top[j],
                top_score=score,
                top_correct=j in right,
                priority=position[j],
                selected_25=position[j] <= 74,
            )
        assert sorted(position.values()) == list(range(1, 297))
        numeric(
            metrics[m],
            questions=296,
            candidates=2733,
            answerable=len(eligible),
            correct_first=len(right),
            accuracy_first=len(right) / len(eligible),
            mrr=math.fsum(rr) / len(rr),
        )
        choices = {
            f"k{pct}": {j for j in top if position[j] <= 296 * pct // 100}
            for pct in (10, 25, 50, 75, 100)
        }
        if m in thresholds:
            for rule in ("default", "accuracy", "fpr"):
                value = thresholds[m][rule]["threshold"]
                numeric(policies[m, rule], threshold=value)
                choices[rule] = {j for j, i in top.items() if z[i] >= value}
        for rule, chosen in choices.items():
            r = policies[m, rule]
            valid = right & chosen
            absent = chosen - eligible
            states[m, rule] = chosen, valid, absent
            numeric(
                r,
                retained=len(chosen),
                coverage=len(chosen) / 296,
                correct=len(valid),
                incorrect=len(chosen - valid),
                wrong_candidate=len((chosen & eligible) - valid),
                absent_issued=len(absent),
                absent_total=296 - len(eligible),
                absent_rate=len(absent) / (296 - len(eligible)),
                recall=len(valid) / len(eligible),
            )
            if chosen:
                numeric(r, precision=len(valid) / len(chosen))
        print("Verified WikiQA", m, "correct in 74 replies:", len(states[m, "k25"][1]))
    for d in rows("transitions.csv"):
        key = d["policy"]
        a, ya, na = states[d["mode"], key]
        b, yb, nb = states[d["reference"], key]
        numeric(
            d,
            retained=len(a),
            reference_retained=len(b),
            intersection=len(a & b),
            new_answers=len(a - b),
            dropped=len(b - a),
            gained=len(ya - yb),
            lost=len(yb - ya),
            new_errors=len((a - ya) - (b - yb)),
            corrected_or_dropped=len((b - yb) - (a - ya)),
            new_absent=len(na - nb),
            dropped_absent=len(nb - na),
            delta_correct=len(ya) - len(yb),
        )
    diffs = rows("differences.csv")
    for d in diffs:
        delta = len(states[d["mode"], "k25"][1]) - len(states[d["reference"], "k25"][1])
        numeric(d, budget=74, extra=delta, delta=delta / 74)
    core = next(d for d in diffs if d["mode"] == "pair" and d["reference"] == "u8")
    passed = float(core["delta"]) >= 0.05 and float(core["lo95"]) > 0
    d = json.loads((OUTPUT / "decision.json").read_text())
    assert d["I_transfer"] == passed
    assert d["I_superior"] == (
        passed and len(modes) == 4 and all(float(x["lo95"]) > 0 for x in diffs if x["mode"] == "pair")
    )
    print("Verified policies and transitions. CI resampling is in wiki_report.py.")


if __name__ == "__main__":
    main()
