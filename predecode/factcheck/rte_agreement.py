"""Descriptive cross-model decisions on the same 277 RTE text pairs.

These are two different model exports, tokenizers and runs. An apparent
agreement does not imply correctness. No detector selection is performed.
"""

import argparse
import csv
import gzip
import io
from pathlib import Path


def data():
    with Path("portability/per_pair.csv").open(encoding="utf-8") as f:
        mini = {int(r["idx"]): r for r in csv.DictReader(f)}
    with Path("portability/precision_per_pair.csv").open(encoding="utf-8") as f:
        fixed = {int(r["idx"]): r for r in csv.DictReader(f)}
    with gzip.open("multi_results/classified.tsv.gz", "rt", encoding="utf-8") as f:
        debert = {int(r["idx"]): r for r in csv.DictReader(f, delimiter="\t") if r["model"] == "rte_deberta"}
    assert len(mini) == 277 and mini.keys() == fixed.keys() == debert.keys()
    for i, r in mini.items():
        assert r["gold_entailment"] == fixed[i]["gold_entailment"] == debert[i]["gold"]
    for mode in ("s8", "precision", "u8", "fp32"):
        s = fixed if mode == "precision" else mini
        key = "remote_entails" if mode == "precision" else f"remote_{mode}_entails"
        x = [(int(s[i][key]), int(debert[i][mode + "_class"]), int(debert[i]["gold"])) for i in sorted(mini)]
        yes = sum(bool(a and b) for a, b, y in x)
        no = sum(not (a or b) for a, b, y in x)
        correct = sum(a == b == y for a, b, y in x)
        yield dict(
            mode=mode,
            pairs=len(x),
            minilm_yes=sum(a for a, b, y in x),
            deberta_yes=sum(b for a, b, y in x),
            both_yes=yes,
            both_no=no,
            disagree=len(x) - yes - no,
            both_correct=correct,
            both_wrong=yes + no - correct,
            joint_false_positives=sum(bool(a and b and not y) for a, b, y in x),
            joint_false_negatives=sum(bool(not a and not b and y) for a, b, y in x),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = list(data())
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path = Path("rte_agreement.csv")
    if args.write:
        path.write_text(text.getvalue())
    else:
        assert path.read_text() == text.getvalue()
    print("RTE cross-model totals verified, 277 pairs in four settings.")


if __name__ == "__main__":
    main()
