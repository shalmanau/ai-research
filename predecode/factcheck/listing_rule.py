"""Descriptive analysis of every nonzero unknown-field warning, without padding the queue."""

import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from audit import tie

OUT = Path("listing_rule_results")
SCORES = Path("listing_results")
NBOOT = 2000


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def capture(rows):
    # Re-run the actual CLI on unannotated inputs. Ground truth is joined after selection.
    from listing_input import data
    from listing_signals import RX
    from review_listing import missing, FIELDS

    def inputs():
        for _, record, answers in data("test", blind=True):
            for ans in answers:
                assert "labels" not in ans
                yield json.dumps(dict(id=ans["id"], record=record["source_info"], answer=ans["response"]))

    selected = {f"{x['id']}:{x['sentence'] - 1}": x for x in missing(inputs())}
    assert set(selected) == {r["uid"] for r in rows if int(r["ternary_unknown"])}
    contexts = {r["id"]: r for _, _, group in data("test", blind=False) for r in group}
    field_id = {"attributes." + v: k for k, v in FIELDS.items()}
    events = []
    for r in rows:
        if r["uid"] not in selected:
            continue
        x = selected[r["uid"]]
        a, b = int(r["a"]), int(r["b"])
        assert (a, b) == (x["start"], x["end"])
        assert len(x["check"]) == int(r["ternary_unknown"])
        ans = contexts[r["answer"]]
        assert x["text"] == ans["response"][a:b]
        spans = [
            (z["start"], z["end"])
            for z in ans["labels"]
            if z.get("due_to_null") and not z.get("implicit_true")
        ]
        for item in x["check"]:
            name = field_id[item["field"]]
            # Do any literal occurrences of this field keyword overlap an annotated null span?
            hits = list(RX[name].finditer(x["text"]))
            assert hits
            overlap = any(a + m.start() < d and c < a + m.end() for m in hits for c, d in spans)
            assert int(overlap) <= int(r["null_y"])
            events.append(
                dict(
                    uid=r["uid"],
                    kind=name,
                    positive=int(item["assertion"] == "да"),
                    status=item["status"],
                    in_review=int(item["mentioned_in_customer_reviews"]),
                    keyword_overlaps_null=int(overlap),
                )
            )
    with gzip.GzipFile(OUT / "test_fields.tsv.gz", "wb", mtime=0) as f:
        import io

        with io.TextIOWrapper(f, encoding="utf-8", newline="") as text:
            w = csv.DictWriter(text, fieldnames=events[0].keys(), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(events)
    (OUT / "field_names.json").write_text(json.dumps(FIELDS, sort_keys=True, indent=2) + "\n")
    print("CLI re-run agrees with every test flag. Field-level warnings", len(events))


def outcome(rows, mask):
    take = [r for r, z in zip(rows, mask, strict=True) if z]
    n = len(rows)
    found_y = sum(int(r["y"]) for r in take)
    found_z = sum(int(r["null_y"]) for r in take)
    all_y = sum(int(r["y"]) for r in rows)
    all_z = sum(int(r["null_y"]) for r in rows)
    return dict(
        n=n,
        n_sources=len({r["source"] for r in rows}),
        warnings=len(take),
        share=len(take) / n,
        n_error=all_y,
        n_null=all_z,
        found_error=found_y,
        found_null=found_z,
        precision=found_y / len(take) if take else None,
        null_precision=found_z / len(take) if take else None,
        recall=found_y / all_y if all_y else None,
        null_recall=found_z / all_z if all_z else None,
    )


def by_group(split, rows):
    groups = []
    masks = {
        "any": lambda r: int(r["ternary_unknown"]) > 0,
        "affirmed": lambda r: int(r["ternary_unknown_positive"]) > 0,
        "denied": lambda r: int(r["ternary_unknown_negative"]) > 0,
        "both": lambda r: int(r["ternary_unknown_positive"]) > 0 and int(r["ternary_unknown_negative"]) > 0,
    }
    for model in ["all"] + sorted({r["model"] for r in rows}):
        rr = rows if model == "all" else [r for r in rows if r["model"] == model]
        for key, f in masks.items():
            groups.append(dict(split=split, model=model, direction=key, **outcome(rr, map(f, rr))))
    return groups


def by_field(rows):
    flags = load(OUT / "test_fields.tsv.gz")
    index = {r["uid"]: r for r in rows}
    keys = json.loads((OUT / "field_names.json").read_text())
    counts = defaultdict(list)
    for event in flags:
        counts[event["uid"]].append(event)
    for r in rows:
        matches = counts[r["uid"]]
        assert len(matches) == int(r["ternary_unknown"])
        assert sum(int(x["positive"]) for x in matches) == int(r["ternary_unknown_positive"])
    summary = []
    for group, values in [
        ("kind", keys),
        ("status", ["absent", "null", "partial", "unrecognized"]),
        ("positive", ["0", "1"]),
        ("in_review", ["0", "1"]),
    ]:
        for value in values:
            ev = [e for e in flags if e[group] == value]
            subset = {e["uid"] for e in ev}
            summary.append(
                dict(
                    group=group,
                    value=value,
                    events=len(ev),
                    sentences=len(subset),
                    error_sentences=sum(int(index[k]["y"]) for k in subset),
                    null_sentences=sum(int(index[k]["null_y"]) for k in subset),
                    keyword_overlaps=sum(int(e["keyword_overlaps_null"]) for e in ev),
                )
            )
    dump(OUT / "test_field_summary.csv", summary)


def compare(split, rows):
    sources = sorted({r["source"] for r in rows})
    source = {s: i for i, s in enumerate(sources)}
    ids = np.asarray([source[r["source"]] for r in rows])
    y = np.asarray([int(r["y"]) for r in rows], dtype=np.int32)
    z = np.asarray([int(r["null_y"]) for r in rows], dtype=np.int32)
    flag = np.asarray([int(r["ternary_unknown"]) > 0 for r in rows])
    assert np.array_equal(flag, np.asarray([float(r["score_unknown_only"]) > 0 for r in rows]))
    ties = np.asarray([tie(r["uid"]) for r in rows], dtype=np.uint64)
    rng = np.random.default_rng(43307)
    draws = rng.multinomial(len(sources), np.full(len(sources), 1 / len(sources)), size=NBOOT).astype(
        np.int32
    )
    methods = ["unknown_only", "ternary"] + (["tiny"] if split == "test" else [])
    metrics = ["share", "recall", "null_recall", "precision", "null_precision"]
    obs = {}
    boots = {}
    exact = []
    for name in methods:
        scores = np.asarray([float(r["score_" + name]) for r in rows])
        order = np.lexsort((ties, -scores))
        chosen = np.zeros(len(rows), dtype=bool)
        chosen[order[: flag.sum()]] = True
        if name == "unknown_only":
            assert np.array_equal(chosen, flag)
        stat = outcome(rows, chosen)
        exact.append(dict(split=split, method=name, **stat))
        obs[name] = np.asarray([stat[k] for k in metrics])
        values = []
        for i in range(0, NBOOT, 32):
            reps = draws[i : i + 32, ids[order]]
            budget = reps[:, flag[order]].sum(1)
            assert np.all(budget > 0)
            prefix = np.cumsum(reps, axis=1, dtype=np.int32)
            use = np.clip(budget[:, None] - prefix + reps, 0, reps)
            a, b = (use * y[order]).sum(1), (use * z[order]).sum(1)
            values.append(
                np.column_stack(
                    [
                        budget / reps.sum(1),
                        a / (reps * y[order]).sum(1),
                        b / (reps * z[order]).sum(1),
                        a / budget,
                        b / budget,
                    ]
                )
            )
        boots[name] = np.vstack(values)
    contrasts = []
    for name in methods:
        for ref in (["none"] + methods[1:] if name == "unknown_only" else ["none"]):
            batch = boots[name] - boots.get(ref, 0)
            estimate = obs[name] - obs.get(ref, 0)
            for i, key in enumerate(metrics):
                lo, hi = np.percentile(batch[:, i], [2.5, 97.5])
                contrasts.append(
                    dict(
                        split=split,
                        method=name,
                        reference=ref,
                        metric=key,
                        estimate=estimate[i],
                        lo95=lo,
                        hi95=hi,
                        reps=NBOOT,
                    )
                )
    return exact, contrasts


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="also replay the CLI against original sources")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for line in Path("listing_rule_plan.sha256").read_text().splitlines():
        sha, name = line.split()
        assert digest(Path(name)) == sha
    if not args.capture:
        for name, sha in json.loads((OUT / "files.json").read_text()).items():
            assert digest(OUT / name) == sha
    groups, stats, comparisons = [], [], []
    for split in ("validation", "test"):
        rows = load(SCORES / f"{split}_scores.tsv.gz")
        groups.extend(by_group(split, rows))
        if split == "test":
            if args.capture:
                capture(rows)
            by_field(rows)
        exact, change = compare(split, rows)
        stats.extend(exact)
        comparisons.extend(change)
    dump(OUT / "by_generator.csv", groups)
    dump(OUT / "matched.csv", stats)
    dump(OUT / "intervals.csv", comparisons)
    for r in stats:
        print(r)
    manifest = {p.name: digest(p) for p in sorted(OUT.iterdir()) if p.name != "files.json"}
    (OUT / "files.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
