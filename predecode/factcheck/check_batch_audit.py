"""Audit the local batch check against the packet experiment without reading labels."""

import argparse
import gzip
import json
import math
from pathlib import Path
import tempfile
from urllib.request import urlopen

from batch_common import digest, MODEL, TASK
from check_batch import compare, encode, packets, prepare, signed_stream

ROOT = Path("batch_results")


def synthetic():
    a = [[0.0]] * 128
    b = [[-1.0]] * 4 + a[4:]
    y = compare(a, b, 1)
    assert y["changed"] == 4 and y["blocks_with_changes"] == 1
    assert y["rate"] == 4 / 128
    assert compare([[0, 0, 0]], [[0, 0, 1]], 1)["changed"] == 0
    assert compare([[0, 0, 0]], [[0, 0, 1]], 2)["changed"] == 1
    for invalid in ([[math.nan]], [[math.inf]], [[]], [[1.0, 2.0]]):
        try:
            compare([[0]], invalid, 1)
        except ValueError:
            pass
        else:
            raise ValueError("invalid logit shape or value accepted")
    positions = {}
    for mode in ("A", "B"):
        pos = {}
        for indices, w in packets([10 + i % 9 for i in range(128)], mode):
            for j, i in enumerate(indices):
                assert i not in pos
                pos[i] = (j, w, set(indices) - {i})
        positions[mode] = pos
    for i in range(128):
        a, b = (positions[k][i] for k in ("A", "B"))
        assert a[:2] == b[:2] and len(a[2] | b[2]) == 14
    print("Verified binary and multiclass controls, input shapes and seven new peers.")


def fiction():
    path = Path("cache/model_check/fictional_batch.jsonl")
    path.parent.mkdir(exist_ok=True, parents=True)
    records = [
        {
            "text": f"The train for platform {i+1} is due at the station on Tuesday.",
            "pair": f"The train for platform {i+1} arrives on {'Tuesday' if i%2 else 'Friday'}.",
        }
        for i in range(64)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert len(prepare(path)) == 64
    print(path)


def load():
    raw = (ROOT / "raw.json.gz").read_bytes()
    assert digest(raw) == json.loads((ROOT / "files.json").read_text())["raw.json.gz"]
    return json.loads(gzip.decompress(raw))["test"]


def offline(stage):
    import csv

    with (ROOT / "packets.csv").open() as f:
        reports = list(csv.DictReader(f))
    seen = 0
    for r in reports:
        if not r["reference"].endswith("_B"):
            continue
        a, b = ([[z] for z in stage["results"][r[k]]["values"]] for k in ("method", "reference"))
        result = compare(a, b, 1)
        assert result["changed"] == int(r["changed"]) and result["n"] == int(r["n"])
        for x, y in (
            ("rate", "rate"),
            ("mean_absolute_score_difference", "mae"),
            ("maximum_absolute_score_difference", "max_delta"),
        ):
            assert math.isclose(result[x], float(r[y]), abs_tol=1.0e-12)
        print("Verified", r["method"], r["reference"], result["changed"], "switches")
        seen += 1
    assert seen == 3


def fetch(asset):
    url, sha, n = asset
    for suffix in ("", "?download=true", ""):
        try:
            with urlopen(url + suffix, timeout=100) as f:
                data = f.read()
            if len(data) == n and digest(data) == sha:
                return data
        except OSError:
            pass
    raise RuntimeError("Unable to verify pinned asset")


def inputs(stage):
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    buf = pa.BufferReader(fetch(TASK["file"]))
    material = (
        pq.ParquetFile(buf).read(columns=["idx", "question", "sentence"], use_threads=False).to_pylist()
    )
    source = {r["idx"]: r for r in material}
    ordered = sorted(stage["rows"]["ids"])
    lines = [json.dumps(dict(text=source[i]["question"], pair=source[i]["sentence"])) for i in ordered]
    scratch = Path("cache/tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="batch_cli_") as folder:
        path = Path(folder) / "inputs.jsonl"
        path.write_text("\n".join(lines) + "\n")
        tokenizer = Path(folder) / "tokenizer.json"
        tokenizer.write_bytes(fetch(MODEL["files"]["tokenizer"]))
        rows, pad, truncated = encode(prepare(path), tokenizer, None)
    assert [ordered[t[0]] for t in rows] == stage["rows"]["ids"]
    assert truncated == stage["rows"]["n_truncated"] and pad == 0
    types = {k: np.int64 for k in ("input_ids", "attention_mask", "token_type_ids")}
    for mode in ("A", "B"):
        expected = stage["layouts"][mode]
        count = 0
        for indices, feed in signed_stream(rows, mode, pad, types, np):
            if indices is None:
                assert feed == (expected["feed_sha256"], expected["rows_sha256"])
                break
            count += len(indices)
        assert count == len(ordered)
        print("Matched", mode, "all", count, "rows and complete input tensors", feed[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true", help="write 64 fictional examples under cache/")
    parser.add_argument(
        "--inputs", action="store_true", help="download tokenizer and public QNLI inputs for signature checks"
    )
    parser.add_argument("--synthetic", action="store_true", help="only run synthetic tests")
    args = parser.parse_args()
    synthetic()
    if args.examples:
        fiction()
        return
    if not args.synthetic:
        stage = load()
        offline(stage)
        if args.inputs:
            inputs(stage)


if __name__ == "__main__":
    main()
