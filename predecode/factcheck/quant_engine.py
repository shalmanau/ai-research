"""One-CPU-worker routines for the independent activation quantization experiment."""

import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

from batch_engine import batches, fetch, machine, open_session, profile, read, save, setup
from batch_common import TASK, digest
from quant_common import CAL, NTEST, GROUPS, encode_rows, experiments, select
from restore_u8 import Conversion

import numpy as np


def metadata():
    host = machine()
    for path in ("quant_engine.py", "quant_common.py", "restore_u8.py"):
        host["hashes"][path] = digest(Path(path).read_bytes())
    return host


def inputs(stage, cache=True):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    buf = pa.BufferReader(fetch("dataset", cache))
    data = pq.ParquetFile(buf).read(columns=TASK["fields"], use_threads=False).to_pylist()
    items, info = encode_rows(data, fetch("tokenizer", cache), stage)
    schedules = {}
    layouts = {}
    for s in ("A", "B"):
        schedules[s], layouts[s] = batches(items, info, s, False)
    assert layouts["A"]["rows_sha256"] == layouts["B"]["rows_sha256"]
    assert layouts["A"]["widths"] == layouts["B"]["widths"]
    return info, schedules, layouts


def resident():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("no per-process memory statistic")


def trial(blob, groups, feeds, smoke=False):
    signature = digest(blob)
    before = resident()
    t = time.process_time()
    session = open_session(blob)
    create = time.process_time() - t
    assert {q.name for q in session.get_inputs()} == {"input_ids", "attention_mask", "token_type_ids"}
    assert all(t.type == "tensor(int64)" for t in session.get_inputs())
    assert len(session.get_outputs()) == 1 and session.get_outputs()[0].name == "logits"
    first = session.run(None, feeds["A"][0][1])[0]
    active = profile(session)
    assert np.isfinite(first).all()
    warm = resident()
    n = sum(len(indices) for indices, _ in feeds["A"])
    logs = np.full(2 * n, np.nan, float)
    timings = {}
    for pos, mode in enumerate(("A", "B")):
        cpu = wall = 0.0
        for indices, arrays in feeds[mode]:
            c, t = time.process_time(), time.monotonic()
            out = session.run(None, arrays)[0]
            cpu += time.process_time() - c
            wall += time.monotonic() - t
            assert out.shape == (len(indices), 1) and np.isfinite(out).all()
            logs[np.asarray(indices) + pos * n] = out[:, 0]
        timings[mode] = dict(cpu=cpu, wall=wall)
    assert np.isfinite(logs).all()
    another = session.run(None, feeds["A"][0][1])[0]
    repeat = float(np.max(np.abs(first - another)))
    assert repeat <= 1.0e-5
    live = resident()
    del session
    gc.collect()
    return dict(
        model_sha256=signature,
        bytes=len(blob),
        indices=groups,
        values=None if smoke else logs.tolist(),
        profile=active,
        create_cpu=create,
        timing=timings,
        repeat_max=repeat,
        before_MiB=before,
        warm_MiB=warm,
        live_MiB=live,
    )


def smoke():
    print("Technical checks on calibration inputs, no reported logits.", flush=True)
    metadata()
    info, feeds, layouts = inputs("cal", cache=False)
    print(
        "Calibration lengths", min(info["lengths"]), max(info["lengths"]), layouts["A"]["widths"], flush=True
    )
    # First batch and its permuted peers use different row IDs. Reindex
    # each for the smoke check only without looking at prediction values.
    feeds = {k: [(list(range(8)), s[0][1])] for k, s in feeds.items()}
    factory = Conversion(fetch("u8", False))
    print("U8 groups", len(factory.groups), flush=True)
    for indices in ([0, 1, 2, 3, 4, 5, 72, 73], list(range(GROUPS))):
        blob = factory.variant(indices, validate=True)
        record = trial(blob, indices, feeds, smoke=True)
        assert record["values"] is None
        print("Verified", len(indices), "groups", record["bytes"], record["model_sha256"], flush=True)
        del blob
    print(
        "No logits retained. Peak MiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, flush=True
    )


def work(stage, worker, count):
    assert stage in ("cal", "test") and 0 <= worker < count
    start = time.monotonic()
    host = metadata()
    info, feeds, layouts = inputs(stage)
    factory = Conversion(fetch("u8"))
    cal = stage == "cal"
    if cal:
        jobs = [("u8", []), ("fp32", [])] + [(str(i), [i]) for i in range(GROUPS)]
    else:
        jobs = experiments(read("choice.json"), factory.groups)
    assert len(info["ids"]) == (CAL if cal else NTEST)
    todo = jobs[worker::count]
    print(stage, worker, "started", len(todo), "settings", flush=True)
    results = {}
    for name, indices in todo:
        t = time.monotonic()
        graph_cpu = time.process_time()
        if name == "u8":
            blob = factory.blob
        elif name == "fp32":
            blob = fetch("fp32")
        else:
            blob = factory.variant(indices)
        graph_cpu = time.process_time() - graph_cpu
        record = trial(blob, indices, feeds)
        del blob
        record["graph_cpu"] = graph_cpu
        results[name] = record
        print(
            stage,
            worker,
            "finished",
            name,
            len(record["values"]),
            "logits",
            round(time.monotonic() - t, 1),
            "s",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "MiB",
            flush=True,
        )
    status = dict(
        rows=info,
        layouts=layouts,
        host=host,
        groups=factory.groups,
        results=results,
        elapsed=time.monotonic() - start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    save(stage + "_worker_" + str(worker) + ".json", status)


def collect(stage, count):
    results = {}
    stats = []
    same = None
    for k in range(count):
        obj = read(stage + "_worker_" + str(k) + ".json")
        stats.append(dict(elapsed=obj.pop("elapsed"), peak_MiB=obj.pop("peak_MiB")))
        measured = obj.pop("results")
        assert not set(measured) & set(results)
        results.update(measured)
        if same is None:
            same = obj
        else:
            assert same == obj
    if stage == "cal":
        save("choice.json", select(results, same["groups"]))
        print("Choice fixed without task labels.", flush=True)
    else:
        assert set(results) == {j[0] for j in experiments(read("choice.json"), same["groups"])}
    save(stage + ".json", dict(**same, results=results, workers=stats))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        smoke()
    elif cmd == "setup":
        setup()
    elif cmd == "collect":
        collect(sys.argv[2], int(sys.argv[3]))
    else:
        work(cmd, int(sys.argv[2]), int(sys.argv[3]))
