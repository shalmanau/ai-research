"""Descriptive decomposition of new errors and corrections in the projection study."""

import argparse
import csv
import gzip
import io
from pathlib import Path

OUT = Path("batch_results")


def ratio(a, b):
    return a / b if b else None


def transitions(gold, before, after):
    n = len(gold)
    assert n == len(before) == len(after)
    counts = {(t, b, a): 0 for t in (0, 1) for b in (0, 1) for a in (0, 1)}
    for t, b, a in zip(gold, before, after, strict=True):
        counts[t, b, a] += 1
    tn, new_fp, fixed_fp, remaining_fp, remaining_fn, fixed_fn, new_fn, tp = (
        counts[k] for k in sorted(counts)
    )
    positive = sum(int(v) for v in gold)
    negative = n - positive
    new = new_fp + new_fn
    fixed = fixed_fp + fixed_fn
    old_correct = tn + tp + new
    now_correct = tn + tp + fixed
    original_fp = fixed_fp + remaining_fp
    original_fn = fixed_fn + remaining_fn
    final_fp = new_fp + remaining_fp
    final_fn = new_fn + remaining_fn
    old_yes = original_fp + positive - original_fn
    final_yes = final_fp + positive - final_fn
    assert old_correct + fixed - new == now_correct == n - final_fp - final_fn
    return dict(
        n=n,
        positive=positive,
        negative=negative,
        old_correct=old_correct,
        correct=now_correct,
        fixed=fixed,
        new_errors=new,
        changed=fixed + new,
        new_per_case=ratio(new, n),
        new_among_correct=ratio(new, old_correct),
        new_among_changed=ratio(new, fixed + new),
        old_false_positive=original_fp,
        false_positive=final_fp,
        fixed_false_positive=fixed_fp,
        new_false_positive=new_fp,
        remaining_false_positive=remaining_fp,
        new_positive_among_negatives=ratio(new_fp, negative),
        new_positive_among_true_negatives=ratio(new_fp, negative - original_fp),
        new_positive_among_new_errors=ratio(new_fp, new),
        old_fpr=ratio(original_fp, negative),
        fpr=ratio(final_fp, negative),
        old_yes=old_yes,
        yes=final_yes,
        old_wrong_per_yes=ratio(original_fp, old_yes),
        wrong_per_yes=ratio(final_fp, final_yes),
        old_false_negative=original_fn,
        false_negative=final_fn,
        fixed_false_negative=fixed_fn,
        new_false_negative=new_fn,
        remaining_false_negative=remaining_fn,
        old_fnr=ratio(original_fn, positive),
        fnr=ratio(final_fn, positive),
    )


def projection():
    with gzip.open(OUT / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    truth = [int(r["positive"]) for r in rows]
    with (OUT / "metrics.csv").open(encoding="utf-8") as f:
        metrics = {r["mode"]: r for r in csv.DictReader(f)}
    outputs = {k: [int(float(r[k]) >= 0) for r in rows] for k in metrics}
    with (OUT / "quality_differences.csv").open(encoding="utf-8") as f:
        differences = {(r["method"], r["reference"]): r for r in csv.DictReader(f)}
    records = []
    for a, b in differences:
        m = metrics[a]
        d = differences[a, b]
        t = transitions(truth, outputs[b], outputs[a])
        assert t["new_errors"] == int(d["lost"]) and t["fixed"] == int(d["gained"])
        assert all(t[key] == int(m[key]) for key in ("correct", "false_positive", "false_negative"))
        records.append(dict(method=a, reference=b, **t))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records = projection()
    data = io.StringIO()
    w = csv.DictWriter(data, fieldnames=records[0], lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    dest = OUT / "errors_by_type.csv"
    if args.write:
        dest.write_text(data.getvalue())
    else:
        assert dest.read_text() == data.getvalue()
    print("Verified", len(records), "comparisons and both directions of error transitions.")


if __name__ == "__main__":
    main()
