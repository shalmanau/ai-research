"""Descriptive decomposition of the errors in G after each intervention."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from batch_common import digest
from error_paths import transitions

ROOT = Path("quant_results")


def rows():
    for k, expected in json.loads((ROOT / "files.json").read_text()).items():
        assert digest((ROOT / k).read_bytes()) == expected
    with gzip.open(ROOT / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    truth = [int(r["positive"]) for r in scores]
    assert set(truth) == {0, 1} and len(truth) == 1024
    with (ROOT / "quality_differences.csv").open() as f:
        changes = list(csv.DictReader(f))
    out = []
    for r in changes:
        for slot in ("A", "B"):

            def classify(m):
                return [int(float(s[m + "_" + slot]) >= 0) for s in scores]

            before, after = r["reference"], r["method"]
            t = transitions(truth, classify(before), classify(after))
            assert t["fixed"] == int(r["gained_" + slot.lower()])
            assert t["new_errors"] == int(r["lost_" + slot.lower()])
            out.append(dict(mode=after, reference=before, grouping=slot, **t))
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    values = rows()
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=values[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    target = ROOT / "errors_by_type.csv"
    if args.write:
        target.write_text(data.getvalue())
    assert target.read_text() == data.getvalue()
    print("Verified", len(values), "intervention comparisons and new errors by type.")
