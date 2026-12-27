"""Publish an offline two-by-two comparison for study M. Standard library only."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import median

ROOT = Path("factor_results")
MODES = ["narrow_keep", "narrow_drop", "wide_keep", "wide_drop", "u8", "pair"]


def data():
    with gzip.open(ROOT / "scores.tsv.gz", "rt") as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    with (ROOT / "metrics.csv").open() as f:
        metrics = {row["mode"]: row for row in csv.DictReader(f)}
    with (ROOT / "costs.csv").open() as f:
        times = list(csv.DictReader(f))
    assert len(scores) == len({row["idx"] for row in scores}) == 1024
    assert len(times) == 256
    assert [int(r["block"]) for r in scores] == [i//64 for i in range(1024)]
    blocks = []
    for i in range(16):
        rows = scores[64*i:64*(i+1)]
        labels = [int(x["positive"]) for x in rows]
        out = {"p": sum(labels), "n": len(rows)-sum(labels)}
        assert out["p"] and out["n"]
        for m in MODES:
            a = [float(x[m + "_A"]) >= 0 for x in rows]
            b = [float(x[m + "_B"]) >= 0 for x in rows]
            out[m] = [sum(t != s for t,s in zip(a,b,strict=True))]
            for p in (a,b):
                fp = sum(t and not y for t,y in zip(p,labels,strict=True))
                fn = sum(y and not t for t,y in zip(p,labels,strict=True))
                out[m].extend([fp,fn])
        blocks.append(out)
    speeds = {}
    for m in MODES:
        row = metrics[m]
        for j,key in enumerate(("peers_changed","false_positive_a","false_negative_a","false_positive_b","false_negative_b")):
            assert sum(b[m][j] for b in blocks) == int(row[key])
        ratio = median(float(r[m]) / float(r["u8"]) for r in times)
        assert abs(float(row["median_packet_ratio"]) - ratio) < 1e-12
        speeds[m] = ratio
    assert sum(b["n"] for b in blocks)==477
    with (ROOT / "differences.csv").open() as f:
        diffs = {(r["mode"], r["reference"]): r for r in csv.DictReader(f)}
    intervals = []
    for c in ("wide_keep", "narrow_drop"):
        r = diffs["narrow_keep", c]
        intervals.append([float(r[k]) for k in ("lo975","hi975")])
        assert abs(float(metrics["narrow_keep"]["accuracy"]) - float(metrics[c]["accuracy"]) - float(r["delta"])) < 1e-12
    return {"modes": MODES, "blocks": blocks, "speed": speeds, "ci": intervals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args()
    src = Path("factor_view_template.html").read_text(encoding="utf-8")
    page = Path("factor_view.html")
    assert src.count("/* DATA */") == 1
    packed = json.dumps(data(), separators=(",", ":"), allow_nan=False)
    assert "<" not in packed
    out = src.replace("/* DATA */", packed)
    if args.check:
        assert page.read_text(encoding="utf-8") == out
        print("Verified M offline view, 16 blocks, 6 modes, 2 layouts and packet timings.")
    else:
        page.write_text(out, encoding="utf-8")
        print("Wrote", page.name, len(out.encode("utf-8")), "bytes.")


if __name__ == "__main__":
    main()
