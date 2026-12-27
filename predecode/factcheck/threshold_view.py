"""Combine numerical F, H and WikiQA outputs into an offline threshold explorer."""

import csv
import gzip
import json
from pathlib import Path
from batch_common import digest

FILES = {"f": Path("batch_results"), "h": Path("fixed_results"), "i": Path("wiki_results")}
MODES = ("u8", "pair")


def rows(key, name):
    source = FILES[key] / name
    if name.endswith(".gz"):
        with gzip.open(source, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with source.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def payload():
    for source in FILES.values():
        for name, expected in json.loads((source / "files.json").read_text()).items():
            assert digest((source / name).read_bytes()) == expected
    rules = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"]
    result = dict(rules=rules, labels=["Исходный U8", "Две проекции"])
    result["f"] = [
        [int(r["positive"]), float(r["u8_A"]), float(r["activation_only"])]
        for r in rows("f", "scores.tsv.gz")
    ]
    result["h"] = [
        [int(r["positive"]), float(r["u8"]), float(r["pair"])] for r in rows("h", "scores.tsv.gz")
    ]
    result["i"] = []
    queries = {(q["mode"], int(q["query"])): q for q in rows("i", "queries.tsv.gz")}
    for j in range(296):
        a, b = [queries[m, j] for m in MODES]
        assert a["answerable"] == b["answerable"]
        result["i"].append(
            [
                int(a["answerable"]),
                float(a["top_score"]),
                int(a["top_correct"]),
                float(b["top_score"]),
                int(b["top_correct"]),
            ]
        )
    assert len(result["f"]) == len(result["h"]) == 1024
    result["fixed"] = {m: {} for m in MODES}
    result["wiki"] = {m: {} for m in MODES}
    for r in rows("h", "metrics.csv"):
        method, policy = r["model"], r["policy"]
        if policy not in rules[method]:
            continue
        result["fixed"][method][policy] = [
            int(r[k]) for k in ("correct", "false_positive", "false_negative")
        ]
    for r in rows("i", "policies.csv"):
        method, policy = r["mode"], r["policy"]
        if method not in MODES or policy not in rules[method]:
            continue
        result["wiki"][method][policy] = [int(r[k]) for k in ("retained", "correct", "absent_issued")]
    return result


def main():
    template = Path("threshold_view_template.html").read_text()
    assert template.count("/* DATA */") == 1
    packed = json.dumps(payload(), separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = template.replace("/* DATA */", packed)
    Path("threshold_view.html").write_text(html)
    print("Wrote threshold_view.html", len(html.encode()), "bytes")


if __name__ == "__main__":
    main()
