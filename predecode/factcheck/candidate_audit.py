"""Recalculate changes in selected answer text using only exact duplicate row IDs."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen


def h(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    with gzip.open(Path("multi_results") / name, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def duplicates(spec, groups):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    url, sha, n = spec["file"]
    with urlopen(url, timeout=60) as stream:
        raw = stream.read()
    assert h(raw) == sha and len(raw) == n
    data = (
        pq.ParquetFile(pa.BufferReader(raw))
        .read(columns=["question_id", "answer"], use_threads=False)
        .to_pylist()
    )
    assert len(data) == spec["rows"] == len(groups)
    seen = {}
    same = {}
    for i, r in enumerate(data):
        group = h(("multi|wiki|" + str(r["question_id"])).encode())
        assert group == groups[i]
        key = group, r["answer"]
        first = seen.setdefault(key, i)
        if first != i:
            same[i] = first
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", action="store_true", help="download the pinned WikiQA test file and save numeric IDs"
    )
    args = parser.parse_args()
    sha, name = Path("candidate_plan.sha256").read_text().split()
    assert sha == h(Path(name).read_bytes())
    spec = json.loads(Path("multi_files.json").read_text())["tasks"]["wiki"]
    truth = [r for r in read("labels.tsv.gz") if r["task"] == "wiki"]
    index = {int(r["idx"]): r["group"] for r in truth}
    positive = {int(r["idx"]): int(r["positive"]) for r in truth}
    assert sorted(index) == list(range(spec["rows"]))
    path = Path("candidate_duplicates.json")
    if args.capture:
        same = duplicates(spec, index)
        path.write_text(json.dumps(same, indent=2, sort_keys=True) + "\n")
    else:
        same = {int(k): v for k, v in json.loads(path.read_text()).items()}
    assert all(0 <= v < k and index[v] == index[k] and v not in same for k, v in same.items())
    data = defaultdict(list)
    for r in read("ranked_questions.tsv.gz"):
        data[r["model"]].append(r)
    metrics = []
    for model, rs in sorted(data.items()):
        assert len(rs) == len(set(index.values()))
        for a, b in (("s8", "fp32"), ("precision", "fp32"), ("u8", "fp32"), ("s8", "precision")):
            flips = changed = 0
            for r in rs:
                i = int(r[a + "_top_idx"])
                j = int(r[b + "_top_idx"])
                assert index[i] == index[j] == r["question_hash"]
                flips += i != j
                changed += same.get(i, i) != same.get(j, j)
            metrics.append(
                dict(
                    model=model,
                    method=a,
                    reference=b,
                    questions=len(rs),
                    different_candidates=flips,
                    different_text=changed,
                    unchanged_text=flips - changed,
                    duplicate_rows=len(same),
                    questions_with_duplicates=len({index[x] for x in same}),
                    duplicate_label_disagreements=sum(positive[x] != positive[y] for x, y in same.items()),
                )
            )
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=metrics[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(metrics)
    dest = Path("candidate_changes.csv")
    if args.capture:
        dest.write_text(out.getvalue())
    else:
        assert dest.read_text() == out.getvalue()
    print("WikiQA exact-text check", len(metrics), "comparisons,", len(same), "repeated rows")


if __name__ == "__main__":
    main()
