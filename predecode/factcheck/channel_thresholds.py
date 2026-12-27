"""Exploratory transfer of the full-projection F thresholds to the K channel graph."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from channel_report import table
from error_paths import transitions
from batch_common import digest


def calculate():
    path = Path("channel_results/scores.tsv.gz")
    assert digest(path.read_bytes()) == json.loads((path.parent / "files.json").read_text())[path.name]
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    rules = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"]
    gold = [int(r["positive"]) for r in rows]
    assert len(gold) == 1024 and sum(gold) == 547
    records = []
    for policy in ("default", "accuracy", "fpr"):
        thresholds = {
            k: rules["u8" if k == "u8" else "pair"][policy]["threshold"] for k in ("u8", "one", "pair")
        }
        predicted = {k: [int(float(r[k]) >= t) for r in rows] for k, t in thresholds.items()}
        for k, ref in (("one", "u8"), ("one", "pair"), ("pair", "u8")):
            t = transitions(gold, predicted[ref], predicted[k])
            records.append(
                dict(
                    policy=policy,
                    mode=k,
                    reference=ref,
                    threshold=thresholds[k],
                    threshold_ref=thresholds[ref],
                    sensitivity=1 - t["fnr"],
                    sensitivity_ref=1 - t["old_fnr"],
                    **t
                )
            )
    return table(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    output = calculate()
    path = Path("channel_thresholds.csv")
    if args.write:
        path.write_bytes(output)
    assert path.read_bytes() == output
    print("Verified exploratory transfer of 3 pairs of thresholds from F to K.")
