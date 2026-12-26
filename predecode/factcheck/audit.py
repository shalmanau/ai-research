"""Recompute review outcomes with Python's standard library. No model or network."""

import argparse
import csv
import gzip
import hashlib
from collections import defaultdict
import json
import math
from pathlib import Path

OUT = Path("results")


def tie(uid):
    return int.from_bytes(hashlib.blake2b(("tie-" + uid).encode(), digest_size=8).digest(), "big")


def read_scores(name):
    with gzip.open(OUT / f"{name}_scores.tsv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["_tie"] = tie(r["uid"])
        r["_id"] = r["uid"].rsplit(":", 1)[0]
        r["_bad"] = int(r["y"])
    if len({r["uid"] for r in rows}) != len(rows):
        raise AssertionError("non-unique sentence IDs")
    return rows


def caught(q):
    return {r["_id"] for r in q if r["_bad"]}


def by_task(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"]].append(r)
    return groups


def ranked(rows, method):
    return sorted(rows, key=lambda r: (-float(r["score_" + method]), r["_tie"]))


def costs(rows):
    return sum(int(r["words"]) for r in rows)


def verify(name):
    data = by_task(read_scores(name))
    with (OUT / f"{name}_metrics.csv").open(encoding="utf-8") as f:
        metric = list(csv.DictReader(f))
    for r in metric:
        group = data[r["task"]]
        p = float(r["fraction"])
        queue = ranked(group, r["method"])
        top = queue[: int(p * len(group))]
        left = int(p * costs(queue))
        word_queue = []
        for x in queue:
            left -= int(x["words"])
            if left < 0:
                break
            word_queue.append(x)
        n_bad = sum(x["_bad"] for x in group)
        n_bad_answers = len(caught(group))
        check = {
            "n": len(group),
            "n_bad": n_bad,
            "n_bad_answers": n_bad_answers,
            "budget": len(top),
            "n_found": sum(x["_bad"] for x in top),
            "caught_answers": len(caught(top)),
            "words_read": costs(top),
            "words_total": costs(queue),
            "word_n": len(word_queue),
            "words_in_prefix": costs(word_queue),
            "word_n_found": sum(x["_bad"] for x in word_queue),
            "word_caught_answers": len(caught(word_queue)),
            "word_recall": sum(x["_bad"] for x in word_queue) / n_bad,
            "word_answer_recall": len(caught(word_queue)) / n_bad_answers,
        }
        for key, value in check.items():
            if not math.isclose(value, float(r[key]), abs_tol=1e-8):
                raise ValueError(f"{name} {r['method']} {r['task']} {key}: {value} vs {r[key]}")
    return len(metric)


def mechanism(name):
    for task, rows in sorted(by_task(read_scores(name)).items()):
        methods = ["base", "tiny", "lexical_full"] if name != "pilot" else ["base"]
        k = len(rows) // 10
        for base in methods:
            a = ranked(rows, base)[:k]
            b = ranked(rows, "one" if base == "base" else base + "_one")[:k]
            seen_a = {r["_id"] for r in a}
            seen_b = {r["_id"] for r in b}
            if len(seen_b) != k or not seen_a <= seen_b:
                raise AssertionError("queue prefix property violated")
            ca, cb = caught(a), caught(b)
            gains = cb - ca
            losses = ca - cb
            assert not gains & seen_a and len(gains) - len(losses) == len(cb) - len(ca)
            yield dict(
                split=name,
                task=task,
                signal=base,
                n_sentences=len(rows),
                budget=k,
                n_bad_answers=len(caught(rows)),
                base_distinct=len(seen_a),
                newly_reviewed=k - len(seen_a),
                newly_caught=len(gains),
                missed_from_base=len(losses),
                change=len(gains) - len(losses),
                words_base=costs(a),
                words_one=costs(b),
            )


def inspect(name, uid):
    r = next((x for x in read_scores(name) if x["uid"] == uid), None)
    if not r:
        raise ValueError(f"{uid!r} absent from {name}")
    file = Path("cache") / ("dev.jsonl" if name == "pilot" else f"{name}.jsonl")
    if not file.exists():
        raise FileNotFoundError("Run get_data.py and corpus.py locally to recover text")
    with file.open(encoding="utf-8") as f:
        x = next(x for x in map(json.loads, f) if x["source"] == r["source"])
    ans = next(a for a in x["answers"] if a["id"] == r["_id"])
    body = ans["text"][int(r["a"]) : int(r["b"])]
    result = {
        "id": r["uid"],
        "question": x["question"],
        "sentence": body,
        "error": bool(r["_bad"]),
        "scores": {k[6:]: float(v) for k, v in r.items() if k.startswith("score_")},
        "quotes": [],
    }
    for i in range(3):
        j = int(r[f"passage_{i}"])
        if j >= 0:
            s = x["passages"][j][int(r[f"start_{i}"]) : int(r[f"end_{i}"])]
            result["quotes"].append({"passage": j + 1, "text": s, "best_NLI": i == int(r["nli_witness"])})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", nargs=2, metavar=("SPLIT", "SENTENCE_ID"))
    parser.add_argument("--decompose", action="store_true", help="write queue decomposition to stdout")
    args = parser.parse_args()
    sets = ["pilot", "ragtest", "franktest"]
    if args.inspect:
        if args.inspect[0] not in sets:
            parser.error("Choose pilot, ragtest or franktest")
        inspect(*args.inspect)
        return
    if args.decompose:
        import sys

        rows = [r for name in sets for r in mechanism(name)]
        w = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return
    manifest = json.loads((OUT / "result_files.json").read_text())
    for name, value in manifest.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != value:
            raise ValueError(f"Result changed: {name}")
    for name in sets:
        print(f"{name} verified {verify(name)} benchmark rows")


if __name__ == "__main__":
    main()
