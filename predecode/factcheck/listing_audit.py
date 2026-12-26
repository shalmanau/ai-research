"""Recompute the listing thresholds and confidence-free statistics without ML dependencies."""

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from audit import tie

OUT = Path("listing_results")


def check(name):
    with gzip.open(OUT / f"{name}_scores.tsv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with open(OUT / f"{name}_metrics.csv", encoding="utf-8") as f:
        metrics = list(csv.DictReader(f))
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    for r in rows:
        r["_tie"] = tie(r["uid"])
        if int(r["null_y"]) > int(r["y"]):
            raise ValueError("Unknown-related issue without error")
    for ref in metrics:
        p = float(ref["fraction"])
        queue = sorted(rows, key=lambda a: (-float(a["score_" + ref["method"]]), a["_tie"]))
        k = int(p * len(queue))
        pick = queue[:k]
        y = lambda seq: sum(int(r["y"]) for r in seq)
        z = lambda seq: sum(int(r["null_y"]) for r in seq)
        ans = lambda seq: len({r["answer"] for r in seq if int(r["y"])})
        word_budget = int(p * sum(int(r["words"]) for r in queue))
        word_pick = []
        for r in queue:
            word_budget -= int(r["words"])
            if word_budget < 0:
                break
            word_pick.append(r)
        actual = {
            "n": len(rows),
            "budget": k,
            "n_bad": y(rows),
            "n_null": z(rows),
            "n_found": y(pick),
            "null_found": z(pick),
            "caught_answers": ans(pick),
            "recall": y(pick) / y(rows),
            "null_recall": z(pick) / z(rows),
            "word_recall": y(word_pick) / y(rows),
            "word_answer_recall": ans(word_pick) / ans(rows),
        }
        for key, value in actual.items():
            if not math.isclose(value, float(ref[key]), abs_tol=1.0e-8):
                raise ValueError((name, ref["method"], key, value, ref[key]))
    print(name, len(rows), "sentences", len(metrics), "metric rows verified")


if __name__ == "__main__":
    for p, d in json.loads((OUT / "files.json").read_text()).items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest() != d:
            raise ValueError(p)
    for name in ("validation", "test"):
        check(name)
