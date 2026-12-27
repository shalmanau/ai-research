"""Descriptive review-topic sensitivity test for the fixed English dictionary.

All splits were used in prior analyses or training. No new test set is claimed.
"""

import argparse
from collections import defaultdict
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np
from audit import tie
from listing_rule import dump, digest, outcome, load

OUT = Path("listing_review")
TRACE = OUT / "fields.tsv.gz"
SPLITS = ("fit", "validation", "test")
NBOOT = 2000


def capture():
    from corpus import hid
    from listing_input import data
    from review_listing import missing

    def inputs():
        for _, record, answers in data("test", blind=True):
            for ans in answers:
                assert "labels" not in ans
                yield json.dumps(dict(id=ans["id"], record=record["source_info"], answer=ans["response"]))

    selected = {f"{x['id']}:{x['sentence'] - 1}": x for x in missing(inputs(), without_review=True)}
    cols = ("split", "source", "uid", "y", "null_y", "ternary_unknown", "ternary_unknown_review")
    expected = set()
    with gzip.GzipFile(TRACE, "wb", mtime=0) as f:
        with io.TextIOWrapper(f, encoding="utf-8", newline="") as out:
            w = csv.DictWriter(
                out, fieldnames=cols, delimiter="\t", lineterminator="\n", extrasaction="ignore"
            )
            w.writeheader()
            for group in ("train", "test"):
                with gzip.open(f"cache/listing_{group}.csv.gz", "rt", encoding="utf-8") as src:
                    for r in csv.DictReader(src):
                        r["split"] = (
                            group
                            if group == "test"
                            else ("validation" if hid(r["source"]) % 5 == 0 else "fit")
                        )
                        diff = int(r["ternary_unknown"]) - int(r["ternary_unknown_review"])
                        assert diff >= 0
                        if group == "test" and diff:
                            k = r["uid"]
                            expected.add(k)
                            assert len(selected[k]["check"]) == diff
                            assert (int(r["a"]), int(r["b"])) == (selected[k]["start"], selected[k]["end"])
                        w.writerow(r)
    assert expected == set(selected)
    print("Independent CLI checks agree with all test selections", len(expected))


def intervals(split, rows):
    # Re-sample complete source records. Decisions use a fixed rule, no quantile fitting.
    data = defaultdict(lambda: np.zeros(9, dtype=np.int64))
    for r in rows:
        a = int(r["ternary_unknown"]) > 0
        b = int(r["ternary_unknown"]) > int(r["ternary_unknown_review"])
        y, z = int(r["y"]), int(r["null_y"])
        data[r["source"]] += np.array([1, y, z, a, a * y, a * z, b, b * y, b * z], dtype=np.int64)
    g = np.stack([data[k] for k in sorted(data)])
    rng = np.random.default_rng(90741)
    draws = rng.multinomial(len(g), np.full(len(g), 1 / len(g)), size=NBOOT)
    stats = np.vstack((g.sum(0), draws @ g))
    cols = []
    for i, method in [(3, "any"), (6, "without_topic_in_reviews")]:
        n, errors, nulls, a, b, c = stats[:, [0, 1, 2, i, i + 1, i + 2]].T
        for metric, values in [
            ("share", a / n),
            ("precision", b / a),
            ("null_precision", c / a),
            ("recall", b / errors),
            ("null_recall", c / nulls),
        ]:
            lo, hi = np.percentile(values[1:], [2.5, 97.5])
            cols.append(
                dict(
                    split=split,
                    method=method,
                    metric=metric,
                    estimate=values[0],
                    lo95=lo,
                    hi95=hi,
                    reps=NBOOT,
                )
            )
    return cols


def summary(split, rows):
    any_missing = [int(r["ternary_unknown"]) > 0 for r in rows]
    no_review = [int(r["ternary_unknown"]) > int(r["ternary_unknown_review"]) for r in rows]
    policies = {"any": any_missing, "without_topic_in_reviews": no_review}
    if split == "test":
        test = {r["uid"]: r for r in load(Path("listing_results/test_scores.tsv.gz"))}
        assert set(test) == {r["uid"] for r in rows}
        for name in ("ternary", "tiny"):
            ids = sorted(test, key=lambda k: (-float(test[k]["score_" + name]), tie(k)))
            first = set(ids[: sum(no_review)])
            policies[name] = [r["uid"] in first for r in rows]
    return [dict(split=split, method=name, **outcome(rows, mask)) for name, mask in policies.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", action="store_true", help="verify the CLI on the test and reuse the C feature tables"
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for line in Path("review_filter_plan.sha256").read_text().splitlines():
        sha, name = line.split()
        assert digest(Path(name)) == sha
    if args.capture:
        capture()
    else:
        for name, sha in json.loads((OUT / "files.json").read_text()).items():
            assert digest(OUT / name) == sha
    groups = defaultdict(list)
    for r in load(TRACE):
        groups[r["split"]].append(r)
    assert set(groups) == set(SPLITS)
    seen = set()
    stats, errors = [], []
    for split in SPLITS:
        rows = groups[split]
        sources = {r["source"] for r in rows}
        assert not sources & seen
        seen.update(sources)
        stats.extend(summary(split, rows))
        errors.extend(intervals(split, rows))
    dump(OUT / "metrics.csv", stats)
    dump(OUT / "intervals.csv", errors)
    events = load(Path("listing_rule_results/test_fields.tsv.gz"))
    hit_rows = []
    null_ids = {row["uid"] for row in groups["test"] if int(row["null_y"])}
    for policy in ("any", "without_topic_in_reviews"):
        trigger = [row for row in events if policy == "any" or not int(row["in_review"])]
        ids = {row["uid"] for row in trigger}
        overlapping = [row for row in trigger if int(row["keyword_overlaps_null"])]
        specific = {row["uid"] for row in overlapping}
        assert specific.issubset(ids & null_ids)
        hit_rows.append(
            dict(
                method=policy,
                field_warnings=len(trigger),
                overlapping_fields=len(overlapping),
                sentence_warnings=len(ids),
                null_sentences=len(ids & null_ids),
                sentences_with_overlapping_field=len(specific),
            )
        )
    dump(OUT / "localization.csv", hit_rows)
    manifest = {
        p.name: digest(p)
        for p in [TRACE, OUT / "metrics.csv", OUT / "intervals.csv", OUT / "localization.csv"]
    }
    (OUT / "files.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    for r in stats:
        print(r["split"], r["method"], r["warnings"], r["n"], r["found_error"], r["found_null"], r["n_null"])


if __name__ == "__main__":
    main()
