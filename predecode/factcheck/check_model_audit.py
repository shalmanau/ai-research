"""Standard-library tests and replay of the actual short runs without their labels."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import tempfile

from check_model import decisions, compare, prepare


def synthetic():
    index = [(i, i) for i in range(32)]
    base = decisions(index, [[-20.0]] * 32, False, 1)
    for k in (3, 4):
        other = decisions(index, [[20.0]] * k + [[-20.0]] * (32 - k), False, 1)
        result = compare(base, other, False)
        assert result["changed"] == k and result["signal"] == (k == 4)
    ties = decisions(index, [[0, 0, 0]] * 32, False, 1)
    near = decisions(index, [[0, 0.01, 0]] * 32, False, 1)
    small = compare(ties, near, False)
    assert small["changed"] == 32 and not small["signal"]
    candidates = [(2 * i + j, i) for i in range(32) for j in (1, 0)]
    one = decisions(candidates, [[0.0]] * 64, True, 1)
    assert all(one[i] == (2 * i, None) for i in range(32))
    two = decisions(candidates, [[1.0], [0.0]] * 4 + [[0.0]] * 56, True, 1)
    assert compare(one, two, True) == dict(
        units=32, changed=4, signal=True, mean_absolute_score_difference=None
    )
    print("Synthetic binary, multiclass and ranking controls passed.")


def emit(dir_name):
    path = Path(dir_name)
    path.mkdir(exist_ok=True, parents=True)
    records = [
        dict(text=f"Shelf {i+1} holds three envelopes.", pair=f"There are {3+i%2} envelopes on shelf {i+1}.")
        for i in range(32)
    ]
    test = path / "fictional_pairs.jsonl"
    test.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert len(prepare(test, False)) == 32
    rank = [
        dict(text=f"What is on shelf {i+1}?", candidates=[x["text"], "All the shelves are empty."])
        for i, x in enumerate(records)
    ]
    test = path / "fictional_ranking.jsonl"
    test.write_text("".join(json.dumps(r) + "\n" for r in rank))
    assert len(prepare(test, True)) == 64
    with tempfile.TemporaryDirectory(dir=path) as d:
        scratch = Path(d) / "bad.jsonl"
        for rows in (
            records[:31],
            records + [records[0]],
            records[:-1] + [records[0]],
            [dict(x, label=1) for x in records],
        ):
            scratch.write_text("".join(json.dumps(r) + "\n" for r in rows))
            try:
                prepare(scratch, False)
            except ValueError:
                continue
            raise ValueError("Invalid input accepted.")
    print("Fictional JSON lines and rejection checks passed.")


def replay():
    out = Path("multi_results")
    raw = json.loads(gzip.decompress((out / "raw.json.gz").read_bytes()))
    with (out / "label_free.csv").open("r", encoding="utf-8") as f:
        probes = list(csv.DictReader(f))
    seen = 0
    for key, m in raw["models"].items():
        if "error" in m:
            print(key, "worker failure")
            continue
        gids = dict(m["metadata"]["inputs"]["order"])
        answers = {}
        rank = key.startswith("wiki_")
        for mode in ("s8", "precision", "u8", "fp32"):
            r = m["results"][mode]["short"]
            answers[mode] = decisions([(i, gids[i]) for i in r["ids"]], r["values"], rank, 1)
        rows = [r for r in probes if r["model"] == key]
        assert len(rows) == 4
        for r in rows:
            stat = compare(answers[r["method"]], answers[r["reference"]], rank)
            assert stat["changed"] == int(r["rebatched_flips"])
            assert stat["signal"] == (r["rebatched_alert"] == "True")
            if not rank:
                assert math.isclose(
                    stat["mean_absolute_score_difference"], float(r["rebatched_mae"]), abs_tol=1.0e-12
                )
            seen += 1
        print(key, "reproduced", len(rows), "short comparisons, 32 units")
    assert seen == len(probes) > 0


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--examples",
        action="store_true",
        help="write two small files under cache/model_check/ and skip panel replay",
    )
    args = p.parse_args()
    synthetic()
    if args.examples:
        emit("cache/model_check")
    else:
        replay()
