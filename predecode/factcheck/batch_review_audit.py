"""Recompute the equal-layout lower bound and both matched queues with the standard library."""

import json
import math
from batch_audit import OUT, near, rows, sigmoid
from batch_common import digest


def decisions(trace, mode):
    result = []
    for r in trace:
        x, y = [float(r[mode + "_" + s]) for s in ("A", "B")]
        gold = int(r["positive"])
        result.append(
            dict(
                idx=int(r["idx"]),
                a=x,
                b=y,
                switched=(x >= 0) != (y >= 0),
                confident=min(sigmoid(abs(x)), sigmoid(abs(y))) >= 0.90,
                error_a=int((x >= 0) != gold),
                error_b=int((y >= 0) != gold),
            )
        )
    return result


def bounds(trace):
    for record in rows("bounds.csv"):
        mode = record["mode"]
        data = decisions(trace, mode)
        count = sum(d["switched"] for d in data)
        mark = len({i // 64 for i, d in enumerate(data) if d["switched"]})
        a = sum(d["error_a"] for d in data)
        b = sum(d["error_b"] for d in data)
        both = sum(d["error_a"] and d["error_b"] for d in data)
        assert count + 2 * both == a + b
        near(
            record,
            n=len(data),
            changed=count,
            blocks_with_changes=mark,
            fixed_error_a=a,
            fixed_error_b=b,
            uniform_error_lower_bound=count / (2 * len(data)),
            observed_mean_error=(a + b) / (2 * len(data)),
            agreement_errors=both,
            both_confident=sum(d["confident"] for d in data),
            confident_switches=sum(d["confident"] and d["switched"] for d in data),
        )
        print("Verified", mode, "equal-weight bound", count, "of", 2 * len(data), "decisions")


def queues(trace):
    data = decisions(trace, "u8")
    keys = ("changed", "low_margin", "mean_score")
    layouts = ("A", "B", "uniform")
    totals = {k: [0, 0] for k in keys}
    quota = 0
    selected = rows("review_selection.tsv.gz")
    batches = rows("review_blocks.csv")
    assert len(batches) == 16 and len(selected) == len(data) == 1024
    for i, record in enumerate(batches):
        start = i * 64
        block = data[start : start + 64]
        changed = {d["idx"] for d in block if d["switched"]}
        k = len(changed)
        quota += k
        near(record, block=i, k=k)
        for j, s in enumerate(layouts[:2]):
            low = sorted(block, key=lambda d: (abs(d[s.lower()]), d["idx"]))
            joint = sorted(
                block, key=lambda d: (abs((sigmoid(d["a"]) + sigmoid(d["b"])) / 2 - 0.5), d["idx"])
            )
            picked = {
                "changed": changed,
                "low_margin": {t["idx"] for t in low[:k]},
                "mean_score": {t["idx"] for t in joint[:k]},
            }
            for name in keys:
                column = name + "_" + s
                ids = picked[name]
                mark = 0
                for d, entry in zip(block, selected[start : start + 64], strict=True):
                    near(entry, idx=d["idx"], block=i, **{column: int(d["idx"] in ids)})
                    mark += int(d["idx"] in ids) * d["error_" + s.lower()]
                near(record, **{column: mark})
                totals[name][j] += mark
    errors = [sum(d["error_" + s.lower()] for d in data) for s in layouts[:2]]
    assert sum(totals["changed"]) == quota
    out = rows("queue.csv")
    assert len(out) == 9
    for record in out:
        s = layouts.index(record["layout"])
        method = record["method"]
        v = totals[method]
        hit = v[s] if s < 2 else sum(v) / 2
        n = errors[s] if s < 2 else sum(errors) / 2
        near(record, n=len(data), review=quota, errors=n, reviewed_errors=hit)
        expected = dict(
            precision=(hit, quota), recall=(hit, n), conditional_error_outside=(n - hit, len(data) - quota)
        )
        for field, (num, den) in expected.items():
            if den:
                near(record, **{field: num / den})
            else:
                assert record[field] == ""
    decision = json.loads((OUT / "review_decision.json").read_text())
    passes = []
    for record in rows("queue_differences.csv"):
        ref = record["reference"]
        gain = (quota - sum(totals[ref])) / 2
        near(record, review=quota, extra_errors=gain, empty_resamples=decision["empty_resamples"])
        if quota:
            near(record, delta=gain / quota)
        else:
            assert not record["delta"]
        passes.append(bool(quota and gain / quota >= 0.05 and record["lo975"] and float(record["lo975"]) > 0))
    assert len(passes) == 2 and decision["F3_review_advantage"] == all(passes)
    print("Verified all matched review queues with", quota, "items over 16 blocks.")


def main():
    for path, sha in json.loads((OUT / "review_files.json").read_text()).items():
        assert digest((OUT / path).read_bytes()) == sha
    trace = rows("scores.tsv.gz")
    bounds(trace)
    queues(trace)


if __name__ == "__main__":
    main()
