"""Offline publication audit. Use python -B -S verify_all.py in this directory.

Checks packaging, fixed plans, point estimates and WikiQA transfer intervals.
No inference or training. Only Python's standard library is needed.
"""

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys

from audit import tie
from release_check import checksum


def run(*names, compare_to=None):
    cmd = [sys.executable, "-B", "-S", *names]
    if compare_to:
        out = subprocess.check_output(cmd, text=True)
        assert out == Path(compare_to).read_text(), compare_to
        print("Verified", compare_to)
    else:
        subprocess.run(cmd, check=True)


def check_sums(doc, base="."):
    for name, value in doc.items():
        path = Path(base) / name
        assert path.is_file() and checksum(path) == value, str(path)


def rows(name):
    if name.endswith(".tsv.gz"):
        with gzip.open(name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with Path(name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def numeric(record, **calculated):
    for k, v in calculated.items():
        if not math.isclose(float(record[k]), v, abs_tol=1.0e-9, rel_tol=1.0e-9):
            raise ValueError(f"{k} expected {v}, found {record[k]}")


def editor():
    check_sums(json.loads(Path("freeze.json").read_text())["sha256"])
    run("audit.py")
    run("audit.py", "--decompose", compare_to="mechanism.csv")
    run("value.py", compare_to="value.csv")
    replay = rows("tool_replay.csv")
    expected = {
        ("ragtest", "QA"): 5699,
        ("ragtest", "Summary"): 4979,
        ("franktest", "CNNDM"): 2547,
        ("franktest", "XSum"): 724,
        ("listing_test", "Data2txt"): 8227,
    }
    assert len(replay) == len(expected)
    assert {(r["split"], r["task"]): int(r["n"]) for r in replay} == expected
    for r in replay:
        n = int(r["n"])
        numeric(r, ranks_match=n, offsets_match=n, six_decimal_scores_match=n)
        assert 0.0 <= float(r["max_abs_difference"]) <= 5.00001e-7
    print("Verified recorded user-tool agreement for", sum(expected.values()), "positions.")


def listings():
    check_sums(json.loads(Path("listing_freeze.json").read_text()))
    run("listing_audit.py")
    for path in ["listing_rule_results", "listing_review"]:
        check_sums(json.loads((Path(path) / "files.json").read_text()), path)
    traces = defaultdict(dict)
    for r in rows("listing_review/fields.tsv.gz"):
        split, uid = r["split"], r["uid"]
        assert uid not in traces[split]
        assert int(r["null_y"]) <= int(r["y"])
        assert 0 <= int(r["ternary_unknown_review"]) <= int(r["ternary_unknown"])
        traces[split][uid] = r
    for split in ("validation", "test"):
        data = traces[split]
        results = rows("listing_results/" + split + "_scores.tsv.gz")
        assert len(results) == len(data)
        for t in results:
            record = data[t["uid"]]
            assert all(t[x] == record[x] for x in ("y", "source", "null_y", "ternary_unknown"))
            record.update(t)
    for group in ("listing_rule_results/matched.csv", "listing_review/metrics.csv"):
        for t in rows(group):
            data = traces[t["split"]]
            method = t["method"]
            all_unknown = {i for i, r in data.items() if int(r["ternary_unknown"])}
            filtered = {
                i
                for i in all_unknown
                if int(data[i]["ternary_unknown"]) > int(data[i]["ternary_unknown_review"])
            }
            if method in ("any", "unknown_only"):
                chosen = all_unknown
            elif method == "without_topic_in_reviews":
                chosen = filtered
            else:
                assert method in ("tiny", "ternary")
                q = sorted(data, key=lambda i: (-float(data[i]["score_" + method]), tie(i)))
                k = len(all_unknown) if "matched" in group else len(filtered)
                chosen = set(q[:k])
            errors = {i for i, r in data.items() if int(r["y"])}
            null = {i for i, r in data.items() if int(r["null_y"])}
            hit = len(errors & chosen)
            null_hit = len(null & chosen)
            numeric(
                t,
                n=len(data),
                n_sources=len({r["source"] for r in data.values()}),
                warnings=len(chosen),
                n_error=len(errors),
                n_null=len(null),
                found_error=hit,
                found_null=null_hit,
                share=len(chosen) / len(data),
                recall=hit / len(errors),
                null_recall=null_hit / len(null),
                precision=hit / len(chosen),
                null_precision=null_hit / len(chosen),
            )
    test = traces["test"]
    events = rows("listing_rule_results/test_fields.tsv.gz")
    total = Counter(e["uid"] for e in events)
    mentions = Counter(e["uid"] for e in events if int(e["in_review"]))
    assert all(
        int(r["ternary_unknown"]) == total[i] and int(r["ternary_unknown_review"]) == mentions[i]
        for i, r in test.items()
    )
    for r in rows("listing_review/localization.csv"):
        selected = [e for e in events if r["method"] == "any" or not int(e["in_review"])]
        ids = {e["uid"] for e in selected}
        direct = [e for e in selected if int(e["keyword_overlaps_null"])]
        null_ids = {i for i in ids if int(test[i]["null_y"])}
        linked = {e["uid"] for e in direct}
        assert linked <= null_ids
        numeric(
            r,
            field_warnings=len(selected),
            overlapping_fields=len(direct),
            sentence_warnings=len(ids),
            null_sentences=len(null_ids),
            sentences_with_overlapping_field=len(linked),
        )
        print("Verified", r["method"], len(ids), "warnings,", len(null_ids), "missing-field sentences")


def deployment():
    run("portability_audit.py")
    source = {r["idx"]: r for r in rows("portability/per_pair.csv")}
    fix = {r["idx"]: r for r in rows("portability/precision_per_pair.csv")}
    assert source.keys() == fix.keys() and len(source) == 277
    golden = {i: int(r["gold_entailment"]) for i, r in source.items()}
    prediction = {}
    for t in rows("confidence.csv"):
        host, mode = t["host"], t["mode"]
        data = fix if mode == "precision" else source
        prefix = host if mode == "precision" else host + "_" + mode
        prediction[host + "_" + mode] = {i: int(t[prefix + "_entails"]) for i, t in data.items()}
        scores = [float(t[prefix + "_p"]) for i, t in data.items() if not golden[i]]
        numeric(
            t,
            n_negative=len(scores),
            negative_mean=sum(scores) / len(scores),
            negative_min=min(scores),
            negative_max=max(scores),
            negative_above_090=sum(x > 0.9 for x in scores),
        )
    changes = rows("quality_changes.csv")
    assert len(changes) == 18
    for r in changes:
        x, y = prediction[r["before"]], prediction[r["after"]]
        metric = r["metric"]
        assert metric in ("accuracy", "false_support", "missed_support")
        keys = [i for i in golden if metric == "accuracy" or golden[i] == int(metric == "missed_support")]
        check = lambda t, i: int((t[i] == golden[i]) == (metric == "accuracy"))
        a = [check(x, i) for i in keys]
        b = [check(y, i) for i in keys]
        numeric(
            r,
            n=len(keys),
            before_count=sum(a),
            after_count=sum(b),
            zero_to_one=sum(u < v for u, v in zip(a, b)),
            one_to_zero=sum(u > v for u, v in zip(a, b)),
            delta=(sum(b) - sum(a)) / len(keys),
        )
    print("Verified observed quality changes and false support above 0.90.")


def panel():
    run("multi_audit.py")
    run("check_model_audit.py")
    run("candidate_audit.py")
    run("rte_agreement.py")
    run("cross_short.py")
    data = json.loads(gzip.decompress(Path("multi_results/raw.json.gz").read_bytes()))
    records = rows("model_input_check.csv")
    assert len(records) == len(data["models"]) == 6
    for row in records:
        model = data["models"][row["model"]]
        inputs = model["metadata"]["inputs"]
        groups = dict(inputs["order"])
        for mode in ("s8", "precision", "u8", "fp32"):
            section = model["results"][mode]["short"]
            assert row["matching_feed_sha256"] == section["feed_sha256"]
            numeric(
                row,
                settings=4,
                rows=len(section["ids"]),
                pad=inputs["pad"],
                units=len({groups[i] for i in section["ids"]}),
            )
    print("Verified all 24 short input signatures.")


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    run("release_check.py")
    for p in Path(".").glob("*.sha256"):
        if p.name == "PUBLIC.sha256":
            continue
        for line in p.read_text().splitlines():
            sha, name = line.split(None, 1)
            assert sha == checksum(name), name
    editor()
    listings()
    deployment()
    panel()
    run("batch_checks.py")
    run("batch_audit.py")
    run("check_batch_audit.py")
    run("batch_review_audit.py")
    run("error_paths.py")
    run("quant_checks.py")
    run("quant_audit.py")
    run("quant_errors.py")
    run("fixed_rules.py")
    run("fixed_audit.py")
    run("wiki_audit.py")
    run("activation_report.py")
    run("channel_report.py")
    run("publish_factor.py")
    if Path("factor_results").is_dir():
        run("factor_report.py")
        run("factor_view.py", "--check")
    run("build_converter.py")
    run("channel_thresholds.py")
    run("locate_report.py")
    run("wiki_multiplicity.py")
    run("wiki_threshold.py")
    run("question_transfer.py")
    run("decisions.py")
    print("Offline point estimates and WikiQA transfer intervals verified. No inference performed.")


if __name__ == "__main__":
    main()
