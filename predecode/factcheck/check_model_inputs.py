"""Rebuild all short token arrays from public inputs via the local CLI code.

Requires the panel results and internet access, plus NumPy, PyArrow and
tokenizers. Downloads neither the model weights nor the label column as a
separate file. Parquet bytes are verified, and only input columns are parsed.
The CLI is given temporary JSONL files, which are removed on exit.
"""

from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from check_model import encode, feed, prepare
from cpu_multi import ORDER, digest


def fetch(spec):
    url, sha, n = spec
    with urlopen(url, timeout=90) as stream:
        raw = stream.read()
    assert len(raw) == n and digest(raw) == sha
    return raw


def inputs(model, task, meta):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    cols = task["fields"]
    assert "label" not in cols
    data = (
        pq.ParquetFile(pa.BufferReader(fetch(task["file"]))).read(columns=cols, use_threads=False).to_pylist()
    )
    assert len(data) == task["rows"]
    ranking = model["task"] == "wiki"
    groups = dict(meta["inputs"]["order"])
    subset = set(sorted(set(groups.values()))[:32])
    pool = defaultdict(list)
    for i, r in enumerate(data):
        idx = i if ranking else r["idx"]
        if idx in groups and groups[idx] in subset:
            unit = r["question_id"] if ranking else idx
            assert digest(f'multi|{model["task"]}|{unit}'.encode()) == groups[idx]
            pool[groups[idx]].append((idx, r))
    assert set(pool) == subset
    lines = []
    order = []
    for group in sorted(pool, key=lambda k: min(x[0] for x in pool[k])):
        rows = sorted(pool[group])
        order.extend(i for i, _ in rows)
        record = {"text": rows[0][1][cols[1]]}
        if ranking:
            assert all(r["question"] == record["text"] for _, r in rows)
            record["candidates"] = [r["answer"] for _, r in rows]
        else:
            assert len(rows) == 1
            if len(cols) > 2:
                record["pair"] = rows[0][1][cols[2]]
        lines.append(json.dumps(record))
    return lines, order


def verify(key, model, task, record, folder, emit=None):
    import numpy as np

    rank = model["task"] == "wiki"
    lines, original = inputs(model, task, record["metadata"])
    path = folder / "inputs.jsonl"
    tokenizer = folder / "tokenizer.json"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tokenizer.write_bytes(fetch(model["files"]["tokenizer"]))
    items = prepare(path, rank)
    rows, pad, cut = encode(items, tokenizer, None)
    assert len(lines) == 32 and len(rows) == len(original) and pad == model["pad"]
    indices = [original[row[0]] for row in rows]
    types = {"tensor(int64)": np.int64, "tensor(int32)": np.int32}
    modes = ("s8", "precision", "u8", "fp32")
    signatures = set()
    for mode in modes:
        result = record["results"][mode]
        assert result["short"]["ids"] == indices
        names = {k: types[t] for k, t, _ in result["profile"]["inputs"]}
        h = hashlib.sha256()
        for i in range(0, len(rows), 8):
            arrays = feed(rows[i : i + 8], pad, names, np)
            for name in sorted(arrays):
                a = arrays[name]
                h.update(str((name, a.shape, a.dtype.str)).encode())
                h.update(a.tobytes())
        assert result["short"]["feed_sha256"] == h.hexdigest(), (key, mode)
        signatures.add(h.hexdigest())
    assert len(signatures) == 1
    print(key, len(rows), "rows matched across", len(modes), "settings", flush=True)
    if emit is not None:
        emit(key, model, indices, rows, pad, next(iter(signatures)))
    return dict(
        model=key,
        units=len(lines),
        rows=len(rows),
        repeated_candidates=len(items) - len({item[2] for item in items}) if rank else 0,
        truncated=cut,
        pad=pad,
        settings=len(modes),
        matching_feed_sha256=signatures.pop(),
    )


def main(emit=None):
    root = Path("multi_results")
    raw = (root / "raw.json.gz").read_bytes()
    assert digest(raw) == json.loads((root / "files.json").read_text())["raw.json.gz"]
    panel = json.loads(gzip.decompress(raw))
    source = Path("multi_files.json").read_bytes()
    assert digest(source) == panel["hashes"]["multi_files.json"]
    index = json.loads(source)
    scratch = Path("cache/tmp")
    scratch.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=scratch, prefix="cli_model_") as folder:
        for key in ORDER:
            result = panel["models"][key]
            if "error" in result:
                print("Missing run", key)
                continue
            model = index["models"][key]
            task = index["tasks"][model["task"]]
            records.append(verify(key, model, task, result, Path(folder), emit))
    with Path("model_input_check.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
