"""Descriptive decomposition of false replies with multiple candidates and fixed model scores.

For each WikiQA query without an answer, take a uniform sample of k distinct scored candidates
or all available candidates if fewer than k. Average the exact probability of issuing any reply.
"""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from wiki_common import digest, OUTPUT


def sample_risk(n, h, k):
    assert 0 <= h <= n and n > 0
    k = min(k, n)
    return 1 - math.comb(n - h, k) / math.comb(n, k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, value in json.loads((OUTPUT / "files.json").read_text()).items():
        assert value == digest((OUTPUT / name).read_bytes())
    thresholds = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"]
    with gzip.open(OUTPUT / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    groups = {}
    for r in rows:
        groups.setdefault(int(r["query"]), []).append(r)
    missing = [g for g in groups.values() if not any(int(r["correct"]) for r in g)]
    assert len(missing) == 170
    with (OUTPUT / "policies.csv").open() as f:
        policies = {(r["mode"], r["policy"]): r for r in csv.DictReader(f)}
    output = []
    for mode in ("u8", "pair"):
        for rule in ("default", "accuracy", "fpr"):
            threshold = thresholds[mode][rule]["threshold"]
            counts = [(len(g), sum(float(r[mode]) >= threshold for r in g)) for g in missing]
            total = sum(n for n, h in counts)
            above = sum(h for n, h in counts)
            observed = sum(h > 0 for n, h in counts)
            assert observed == int(policies[mode, rule]["absent_issued"])
            rates = {
                f"k{k}": math.fsum(sample_risk(n, h, k) for n, h in counts) / len(counts)
                for k in (1, 2, 4, 8, 16)
            }
            full = observed / len(counts)
            assert math.isclose(rates["k1"], math.fsum(h / n for n, h in counts) / len(counts))
            assert math.isclose(full, math.fsum(sample_risk(n, h, n) for n, h in counts) / len(counts))
            output.append(
                dict(
                    mode=mode,
                    policy=rule,
                    threshold=threshold,
                    unanswerable=len(counts),
                    absent_issued=observed,
                    candidates=total,
                    candidates_above=above,
                    pooled_rate=above / total,
                    **rates,
                    all_candidates=full,
                    extra_all_vs_k1=full - rates["k1"],
                )
            )
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=output[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(output)
    target = Path("wiki_multiplicity.csv")
    if args.write:
        target.write_text(text.getvalue())
    assert target.read_text() == text.getvalue()
    print("Verified candidate-count sensitivity on", len(missing), "unanswerable questions.")


if __name__ == "__main__":
    main()
