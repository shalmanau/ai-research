"""Label-blind CPU comparisons on four classifiers and two answer rankers."""

import base64
from collections import Counter
import gc
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
import urllib.request
import zlib

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import onnxruntime as ort

# Reused, verified numerical projections and host inventory are inserted at build time.
PROJECTION = {}
PINS = {"onnxruntime": "1.24.4", "flatbuffers": "25.12.19", "tokenizers": "0.22.2"}
OPT = "ORT_ENABLE_ALL"
OFF = "ORT_DISABLE_ALL"

# BASE_FUNCTIONS


def fetch(spec):
    url, sha, size = spec
    for suffix in ("", "?download=true", ""):
        try:
            with urllib.request.urlopen(url + suffix, timeout=140) as response:
                body = response.read()
            if len(body) == size and digest(body) == sha:
                return body
            del body
            problem = "size or SHA-256 mismatch"
        except OSError as e:
            problem = type(e).__name__
    raise RuntimeError(f"Unable to verify {url}, {problem}")


def hkey(task, i):
    return digest(f"multi|{task}|{i}".encode())


def prep(model, task):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    assert "label" not in task["fields"]
    data = (
        pq.ParquetFile(pa.BufferReader(fetch(task["file"])))
        .read(columns=task["fields"], use_threads=False)
        .to_pylist()
    )
    assert len(data) == task["rows"]
    for i, r in enumerate(data):
        if model["task"] == "wiki":
            r["idx"] = i
    rows = sorted(data, key=lambda r: hkey(model["task"], r["idx"]))[: task["limit"]]
    assert len(rows) == len({r["idx"] for r in rows})
    cols = task["fields"][1:]
    texts = [r[cols[0]] if len(cols) == 1 else (r[cols[0]], r[cols[1]]) for r in rows]
    tok = Tokenizer.from_str(fetch(model["files"]["tokenizer"]).decode())
    known_pads = {tok.token_to_id(x) for x in ("<pad>", "[PAD]")}
    assert model["pad"] in known_pads, (model["pad"], known_pads)
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    enc = tok.encode_batch(texts)
    items = []
    offsets = hashlib.sha256()
    for r, text, e in zip(rows, texts, enc, strict=True):
        check = tok.encode(text) if isinstance(text, str) else tok.encode(*text)
        assert e.ids == check.ids and e.type_ids == check.type_ids and e.offsets == check.offsets
        assert all(e.attention_mask) and 0 < len(e.ids) <= 256
        offsets.update(checksum([r["idx"], e.offsets, e.sequence_ids]).encode())
        group = hkey("wiki", r["question_id"]) if "question_id" in r else hkey(model["task"], r["idx"])
        items.append((r["idx"], group, e.ids, e.type_ids))
    items.sort(key=lambda t: (len(t[2]), t[0]))
    info = dict(
        n=len(items),
        n_groups=len({t[1] for t in items}),
        n_truncated=sum(bool(e.overflowing) for e in enc),
        input_order_sha256=checksum(rows),
        tokens_types_sha256=checksum(items),
        offsets_sha256=offsets.hexdigest(),
        lengths=[min(len(t[2]) for t in items), max(len(t[2]) for t in items)],
        pad=model["pad"],
        batch_size=8,
        order=[[i, g] for i, g, _, _ in items],
    )
    return items, info


def open_session(blob, level, precision=False):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    if precision:
        cfg.add_session_config_entry("session.x64quantprecision", "1")
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cfg.add_session_config_entry("session.inter_op.allow_spinning", "0")
    cfg.enable_profiling = True
    cfg.profile_file_prefix = str(Path.cwd() / ("graph_" + str(os.getpid()) + "_" + str(time.time_ns())))
    return ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])


def profile(sess, level):
    path = Path(sess.end_profiling())
    doc = json.loads(path.read_text())
    events = [e["args"] for e in doc if e.get("cat") == "Node" and e.get("args", {}).get("op_name")]
    hosts = sorted({e.get("provider", "") for e in events})
    assert hosts == ["CPUExecutionProvider"], hosts
    ops = [e["op_name"] for e in events]
    dtypes = Counter()
    for a in events:
        if "MatMul" in a["op_name"] or "Gemm" in a["op_name"]:
            sig = ",".join(
                "/".join(sorted(x)) if isinstance(x, dict) else "?" for x in a.get("input_type_shape", [])
            )
            dtypes[a["op_name"] + "(" + sig + ")"] += 1
    if path.parent == Path.cwd():
        path.unlink()
    return dict(
        level=level,
        operators=dict(Counter(ops)),
        operator_order_sha256=checksum(ops),
        matrix_input_types=dict(dtypes),
        executed_providers=hosts,
        inputs=[[n.name, n.type, n.shape] for n in sess.get_inputs()],
        outputs=[[n.name, n.type, n.shape] for n in sess.get_outputs()],
    )


def feed(batch, pad, names):
    shape = (len(batch), max(len(r[2]) for r in batch))
    ids = np.full(shape, pad, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.int64)
    segments = np.zeros(shape, dtype=np.int64)
    for i, (_, group, tokens, types) in enumerate(batch):
        ids[i, : len(tokens)] = tokens
        mask[i, : len(tokens)] = 1
        segments[i, : len(tokens)] = types
        assert ids[i][mask[i] == 1].tolist() == tokens and segments[i][mask[i] == 1].tolist() == types
    assert np.all(ids[mask == 0] == pad)
    arrays = {"input_ids": ids, "attention_mask": mask, "token_type_ids": segments}
    return {name: arrays[name].astype(dtype, copy=False) for name, dtype in names.items()}


def trial(blob, model, items, level, precision, smoke):
    start = time.monotonic()
    c0 = time.process_time()
    sess = open_session(blob, level, precision)
    create_wall = time.monotonic() - start
    create_cpu = time.process_time() - c0
    names = {
        q.name: {"tensor(int64)": np.int64, "tensor(int32)": np.int32}[q.type] for q in sess.get_inputs()
    }
    assert {"input_ids", "attention_mask"} <= set(names) <= {"input_ids", "attention_mask", "token_type_ids"}
    batches = [items[i : i + 8] for i in range(0, len(items), 8)]
    if smoke:
        batches = [batches[0], batches[-1]]
    elif level == OFF:
        batches = batches[::7]
    h = hashlib.sha256()
    values = []
    rowids = []
    wall = []
    cpu = []
    info = None
    for batch in batches:
        inputs = feed(batch, model["pad"], names)
        for key in sorted(inputs):
            a = inputs[key]
            h.update(str((key, a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        t, c = time.monotonic(), time.process_time()
        out = sess.run(None, inputs)[0]
        cpu.append(time.process_time() - c)
        wall.append(time.monotonic() - t)
        if info is None:
            info = profile(sess, level)
            first = out.copy()
        assert out.shape == (len(batch), model["classes"]) and np.isfinite(out).all()
        rowids.extend(r[0] for r in batch)
        values.extend(out.astype(float).tolist())
    again = sess.run(None, feed(batches[0], model["pad"], names))[0]
    assert np.isfinite(again).all()
    repeat = float(np.max(abs(again - first)))
    ans = dict(
        profile=info,
        precision=precision,
        feed_sha256=h.hexdigest(),
        ids=rowids,
        values=values if not smoke else None,
        repeat_delta=repeat,
        n_batches=len(batches),
        create_wall=create_wall,
        create_cpu=create_cpu,
        run_wall=sum(wall),
        run_cpu=sum(cpu),
        median_batch_wall=float(np.median(wall)),
        total_wall=time.monotonic() - start,
    )
    if level == OPT:
        # New batches made only from the fixed label-free audit subset.
        groups = set(sorted({r[1] for r in items})[:32])
        micro = [r for r in items if r[1] in groups]
        small_batches = [micro[k : k + 8] for k in range(0, len(micro), 8)]
        if smoke:
            small_batches = small_batches[:1]
        microhash = hashlib.sha256()
        short_ids = []
        short_values = []
        wall_s = cpu_s = 0.0
        for batch in small_batches:
            arrays = feed(batch, model["pad"], names)
            for key in sorted(arrays):
                a = arrays[key]
                microhash.update(str((key, a.shape, a.dtype.str)).encode())
                microhash.update(a.tobytes())
            t, c = time.monotonic(), time.process_time()
            out = sess.run(None, arrays)[0]
            cpu_s += time.process_time() - c
            wall_s += time.monotonic() - t
            assert out.shape == (len(batch), model["classes"]) and np.isfinite(out).all()
            short_ids.extend(r[0] for r in batch)
            short_values.extend(out.astype(float).tolist())
        ans["short"] = dict(
            ids=short_ids,
            values=short_values if not smoke else None,
            feed_sha256=microhash.hexdigest(),
            n_batches=len(small_batches),
            run_cpu=cpu_s,
            run_wall=wall_s,
        )
    del sess
    gc.collect()
    return ans


def main():
    key = sys.argv[1]
    smoke = sys.argv[2] == "smoke"
    paths = Path("multi_files.json")
    spec = json.loads(paths.read_text())
    model = spec["models"][key]
    v = versions()
    assert all(v[k] == value for k, value in PINS.items()), v
    t = time.monotonic()
    info = dict(
        worker_sha256=digest(Path(__file__).read_bytes()),
        manifest_sha256=digest(paths.read_bytes()),
        host=cpu_meta(),
        versions=v,
        python=platform.python_version(),
        ort_build=ort.get_build_info(),
        model=key,
        smoke=smoke,
        execution="CPUExecutionProvider, sequential, inter_op=1, intra_op=1",
    )
    projections = stress_test()
    items, info["inputs"] = prep(model, spec["tasks"][model["task"]])
    gc.collect()
    print(
        key,
        "ready",
        len(items),
        "rows",
        info["inputs"]["lengths"],
        "truncated",
        info["inputs"]["n_truncated"],
        flush=True,
    )
    records = {}
    loads = {}
    for variant, plans in [
        (
            "s8",
            [("s8", OPT, False), ("precision", OPT, True), ("off", OFF, False), ("off_precision", OFF, True)],
        ),
        ("u8", [("u8", OPT, False)]),
        ("fp32", [("fp32", OPT, False)]),
    ]:
        t0 = time.monotonic()
        blob = fetch(model["files"][variant])
        loads[variant] = dict(sha256=digest(blob), bytes=len(blob), seconds=time.monotonic() - t0)
        print(key, variant, "verified", len(blob), flush=True)
        for label, level, precision in plans:
            result = trial(blob, model, items, level, precision, smoke)
            records[label] = result
            print(key, label, len(result["ids"]), "rows", round(result["run_cpu"], 2), "CPU s", flush=True)
        del blob
        gc.collect()
    for group in (("s8", "precision", "u8", "fp32"), ("off", "off_precision")):
        assert len({records[k]["feed_sha256"] for k in group}) == 1
        assert all(records[k]["ids"] == records[group[0]]["ids"] for k in group)
    assert len({records[k]["short"]["feed_sha256"] for k in ("s8", "precision", "u8", "fp32")}) == 1
    info.update(
        files=loads,
        elapsed=time.monotonic() - t,
        max_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    output = dict(metadata=info, projection=projections, results=records)
    with gzip.open(key + ".json.gz", "wt", encoding="utf-8", compresslevel=5) as f:
        json.dump(output, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
    print(key, "complete", round(info["elapsed"], 1), "s", round(info["max_rss_MiB"], 1), "MiB", flush=True)


if __name__ == "__main__":
    main()
