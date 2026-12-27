"""Audit both user-facing ranked review tools against published full test queues.

For RAGTruth the same JSONL input path is used as for local user material. For
FRANK only the sentence boundaries from the paper are retained. The methods do
not see ground truth, generator labels or reference scores while predicting.
"""

import csv
import gzip
import json
from pathlib import Path
import lightgbm as lgb
from audit import tie
from corpus import get
from listing_input import data
from review import examples, review
from review_listing import run


def trace(path, column, task):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["task"] == task]
    return sorted(rows, key=lambda r: (-float(r[column]), tie(r["uid"])))


def compare(split, task, actual, expected, risk):
    assert len(actual) == len(expected)
    n_ranks = n_offsets = n_values = 0
    worst = 0.0
    true = {r["uid"]: r for r in expected}
    for actual_row, want in zip(actual, expected, strict=True):
        uid, x = actual_row
        row = true[uid]
        n_ranks += uid == want["uid"]
        n_offsets += (int(row["a"]), int(row["b"])) == (x["start"], x["end"])
        difference = abs(float(row[risk]) - x["risk_score"])
        worst = max(worst, difference)
        n_values += difference <= 0.000000500001
    out = dict(
        split=split,
        task=task,
        n=len(actual),
        ranks_match=n_ranks,
        offsets_match=n_offsets,
        six_decimal_scores_match=n_values,
        max_abs_difference=worst,
    )
    print(out)
    assert n_ranks == n_offsets == n_values == len(actual), out
    return out


def answers(split, task):
    for x in get(split + ".jsonl"):
        if x["task"] != task:
            continue
        for a in x["answers"]:
            raw = json.dumps(
                dict(id=a["id"], question=x["question"], passages=x["passages"], answer=a["text"])
            )
            source, ans = next(examples([raw]))
            if split == "franktest":
                ans["spans"] = [[i, j, 0, 0, 0] for i, j, *_ in a["spans"]]
            yield source, ans


def test_text(split, task):
    found, n, _ = review(answers(split, task), 100000, "one")
    assert len(found) == n
    actual = [(f"{x['id']}:{x['sentence_index']}", x) for x in found]
    expected = trace(Path("results") / (split + "_scores.tsv.gz"), "score_lexical_full_one", task)
    return compare(split, task, actual, expected, "score_lexical_full")


def test_listing():
    def raw():
        for _, record, group in data("test", blind=True):
            for ans in group:
                assert "labels" not in ans
                yield json.dumps(dict(id=ans["id"], record=record["source_info"], answer=ans["response"]))

    m = lgb.Booster(model_file="models/listing_ternary.txt")
    found = run(raw(), m, 100000)
    actual = [(f"{x['id']}:{x['sentence']-1}", x) for x in found]
    expected = trace(Path("listing_results/test_scores.tsv.gz"), "score_ternary", "Data2txt")
    return compare("listing_test", "Data2txt", actual, expected, "score_ternary")


if __name__ == "__main__":
    records = [
        test_text(split, task)
        for split, tasks in [("ragtest", ("QA", "Summary")), ("franktest", ("CNNDM", "XSum"))]
        for task in tasks
    ]
    records.append(test_listing())
    with Path("tool_replay.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
