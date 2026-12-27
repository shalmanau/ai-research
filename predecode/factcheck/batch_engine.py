"""Checked U8 projection replacements and fixed-width packet controls for ELECTRA QNLI."""

import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time
from urllib.request import urlopen

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")

import numpy as np
import onnx
from onnx import helper as helper, numpy_helper as nh
import onnxruntime as ort

from batch_common import (
    CAL,
    NTEST,
    N_PROJECTIONS,
    PINNED,
    MODEL,
    TASK,
    checksum,
    digest,
    decide,
    experiments,
    layout,
    selected,
)

ASSETS = {k: MODEL["files"][k] for k in ("fp32", "u8", "tokenizer")}
ASSETS["dataset"] = TASK["file"]


def fetch(kind, cache=True):
    url, sha, n = ASSETS[kind]
    path = Path("inputs_" + kind + ".bin")
    if cache and path.is_file():
        blob = path.read_bytes()
        assert len(blob) == n and digest(blob) == sha
        return blob
    for suffix in ("", "?download=true", ""):
        try:
            with urlopen(url + suffix, timeout=170) as f:
                blob = f.read()
            if len(blob) == n and digest(blob) == sha:
                if cache:
                    path.write_bytes(blob)
                return blob
            del blob
        except OSError:
            pass
    raise RuntimeError(f"Unable to verify {kind} input")


def machine():
    fields = {}
    for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
    flags = [f for f in fields["flags"].split() if f.startswith(("sse", "avx", "xsave", "amx", "fma"))]
    versions = {
        k: importlib.metadata.version(k) for k in [*PINNED, "numpy", "pyarrow", "protobuf", "ml_dtypes"]
    }
    assert all(versions[k] == v for k, v in PINNED.items()), versions
    return dict(
        cpu=fields.get("model name", "unknown"),
        flags=flags,
        machine=platform.machine(),
        python=platform.python_version(),
        versions=versions,
        ort_build=ort.get_build_info(),
        execution="CPUExecutionProvider, one thread, sequential, ORT_ENABLE_ALL",
        hashes={
            p: digest(Path(p).read_bytes())
            for p in ("batch_engine.py", "batch_common.py", "multi_files.json")
        },
    )


def encode(stage, cache=True):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    assert TASK["fields"] == ["idx", "question", "sentence"]
    data = (
        pq.ParquetFile(pa.BufferReader(fetch("dataset", cache)))
        .read(columns=TASK["fields"], use_threads=False)
        .to_pylist()
    )
    picked = selected(data)[stage]
    tok = Tokenizer.from_str(fetch("tokenizer", cache).decode())
    assert tok.token_to_id("[PAD]") == 0
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    pairs = [(r["question"], r["sentence"]) for r in picked]
    items = []
    for r, pair, e in zip(picked, pairs, tok.encode_batch(pairs), strict=True):
        check = tok.encode(*pair)
        assert e.ids == check.ids and e.type_ids == check.type_ids and e.offsets == check.offsets
        assert all(e.attention_mask) and 0 < len(e.ids) == len(e.type_ids) <= 256
        items.append((r["idx"], e.ids, e.type_ids, checksum(e.offsets), int(bool(e.overflowing))))
    items.sort(key=lambda t: (len(t[1]), t[0]))
    info = dict(
        ids=[t[0] for t in items],
        lengths=[len(t[1]) for t in items],
        n_truncated=sum(t[4] for t in items),
        data_sha256=checksum(picked),
        tokens_sha256=checksum(items),
    )
    return items, info


def arrays(items, packet, width):
    shape = len(packet), width
    ids, mask, types = (np.zeros(shape, dtype=np.int64) for _ in range(3))
    for j, k in enumerate(packet):
        _, s, t, _, _ = items[k]
        ids[j, : len(s)] = s
        mask[j, : len(s)] = 1
        types[j, : len(t)] = t
        assert ids[j][mask[j] == 1].tolist() == s and types[j][mask[j] == 1].tolist() == t
    assert np.all(ids[mask == 0] == 0)
    return dict(input_ids=ids, attention_mask=mask, token_type_ids=types)


def batches(items, info, schedule, cal):
    packs = layout(info["lengths"], schedule, cal)
    h = hashlib.sha256()
    row_hashes = [None] * len(items)
    sequence = []
    for packet, width in packs:
        feed = arrays(items, packet, width)
        for k, a in sorted(feed.items()):
            h.update(str((k, a.shape, a.dtype.str)).encode())
            h.update(a.tobytes())
        for j, i in enumerate(packet):
            row_hashes[i] = digest(b"".join(v[j].tobytes() for k, v in sorted(feed.items())))
        sequence.append((packet, feed))
    assert all(row_hashes)
    return sequence, dict(
        feed_sha256=h.hexdigest(),
        rows_sha256=checksum(row_hashes),
        batch_layout_sha256=checksum(packs),
        widths=[width for _, width in packs],
        n_batches=len(sequence),
    )


def unique_consumer(model):
    users = {}
    count = {}
    for i, n in enumerate(model.graph.node):
        for x in n.input:
            users[x] = i
            count[x] = count.get(x, 0) + 1
    return {x: i for x, i in users.items() if count[x] == 1}


def prune(model):
    g = model.graph
    needed = {x.name for x in g.output}
    for i in range(len(g.node) - 1, -1, -1):
        node = g.node[i]
        if any(out in needed for out in node.output):
            needed.update(node.input)
        else:
            del g.node[i]
    for i in range(len(g.initializer) - 1, -1, -1):
        if g.initializer[i].name not in needed:
            del g.initializer[i]


class Variants:
    """Replace only the selected final product. Bias and residual paths stay intact."""

    def __init__(self, quant, float_source):
        self.quant = quant
        graph = onnx.load_model_from_string(quant)
        original = onnx.load_model_from_string(float_source)
        self.init = {x.name: x for x in graph.graph.initializer}
        self.fp = {x.name: x for x in original.graph.initializer}
        q = graph.graph.node
        producers = {output: i for i, n in enumerate(q) for output in n.output}
        users = unique_consumer(graph)
        original_nodes = {n.name: n for n in original.graph.node}
        self.details = []
        self.entries = []
        assert original.opset_import[0].version == graph.opset_import[0].version == 11
        for n in q:
            if n.op_type != "MatMulInteger" or n.input[1] not in self.init:
                continue
            i = len(self.details)
            key = n.input[1].removesuffix("_quantized")
            is_head = n.name.startswith("/classifier/")
            stem = n.name.removesuffix("_quant")
            if is_head:
                stem = stem.removesuffix("_MatMul")
            parent = original_nodes[stem]
            assert parent.op_type == ("Gemm" if is_head else "MatMul")
            assert parent.input[1] == key and self.init[n.input[1]].data_type == onnx.TensorProto.UINT8
            if is_head:
                assert any(a.name == "transB" and a.i == 1 for a in parent.attribute)
            dql = q[producers[n.input[0]]]
            assert dql.op_type == "DynamicQuantizeLinear" and dql.input[0] == parent.input[0]
            assert dql.output[2] == n.input[2]
            cast = q[users[n.output[0]]]
            assert cast.op_type == "Cast"
            mul_idx = users[cast.output[0]]
            mul = q[mul_idx]
            assert mul.op_type == "Mul" and mul.input[0] == cast.output[0]
            scaling = q[producers[mul.input[1]]]
            assert (
                scaling.op_type == "Mul"
                and scaling.input[0] == dql.output[1]
                and scaling.input[1] == key + "_scale"
            )
            assert n.input[3] == key + "_zero_point"
            if not is_head:
                assert mul.output[0] == parent.output[0]
            else:
                bias = q[users[mul.output[0]]]
                assert (
                    bias.op_type == "Add"
                    and bias.output[0] == parent.output[0]
                    and parent.input[2] in bias.input
                )
            entry = dict(
                weight=key,
                transpose=is_head,
                x=dql.input[0],
                xquant=list(dql.output),
                out=mul.output[0],
                mul_idx=mul_idx,
            )
            self.entries.append(entry)
            w, wdq, scale = self.matrices(i)
            err = w - wdq
            units = float(np.max(np.abs(err) / scale))
            residual = float(np.sqrt((err**2).sum(dtype=np.float64) / (w**2).sum(dtype=np.float64)))
            assert np.isfinite(units) and units <= 1.01 and residual < 0.10, (i, units, residual)
            self.details.append(
                dict(
                    index=i,
                    name=stem,
                    weight=key,
                    shape=list(w.shape),
                    weight_relative_error=residual,
                    max_quantization_units=units,
                )
            )
        assert len(self.entries) == N_PROJECTIONS
        assert len({x["weight"] for x in self.entries}) == N_PROJECTIONS

    def matrices(self, index):
        rec = self.entries[index]
        name = rec["weight"]
        w = nh.to_array(self.fp[name])
        if rec["transpose"]:
            w = w.T
        quant = nh.to_array(self.init[name + "_quantized"])
        scale = nh.to_array(self.init[name + "_scale"])
        zero = nh.to_array(self.init[name + "_zero_point"])
        assert quant.shape == w.shape and quant.dtype == zero.dtype == np.uint8
        assert scale.shape == zero.shape == (w.shape[1],) and (scale > 0).all()
        dq = (quant.astype(np.float32) - zero.astype(np.float32)) * scale
        return w, dq, scale

    def variant(self, indices, kind):
        assert len(set(indices)) == len(indices) > 0 and kind in ("both", "activation", "weight")
        model = onnx.load_model_from_string(self.quant)
        g = model.graph
        for i in sorted(indices, key=lambda j: self.entries[j]["mul_idx"], reverse=True):
            rec = self.entries[i]
            w, dq, _ = self.matrices(i)
            pos = rec["mul_idx"]
            assert g.node[pos].output[0] == rec["out"]
            prefix = "restore_" + str(i)
            name = prefix + "_weight"
            matrix = dq if kind == "activation" else w
            g.initializer.append(nh.from_array(np.ascontiguousarray(matrix), name=name))
            x = rec["x"] if kind != "weight" else prefix + "_input"
            g.node[pos].CopyFrom(helper.make_node("MatMul", [x, name], [rec["out"]], name=prefix + "_MatMul"))
            if kind == "weight":
                g.node.insert(
                    pos, helper.make_node("DequantizeLinear", rec["xquant"], [x], name=prefix + "_dequant")
                )
        prune(model)
        assert sum(n.op_type == "MatMulInteger" for n in g.node) == 98 - len(indices)
        assert sum(n.op_type == "MatMul" for n in g.node) == len(indices)
        blob = model.SerializeToString()
        del model
        return blob


def open_session(blob):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cfg.add_session_config_entry("session.inter_op.allow_spinning", "0")
    cfg.enable_profiling = True
    cfg.profile_file_prefix = str(Path.cwd() / ("graph_" + str(os.getpid()) + "_" + str(time.time_ns())))
    return ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])


def profile(sess):
    from collections import Counter

    path = Path(sess.end_profiling())
    doc = json.loads(path.read_text())
    rows = [r["args"] for r in doc if r.get("cat") == "Node" and r.get("args", {}).get("op_name")]
    if path.parent == Path.cwd():
        path.unlink()
    assert {r.get("provider", "") for r in rows} == {"CPUExecutionProvider"}
    return dict(ops=dict(Counter(r["op_name"] for r in rows)), order=checksum([r["op_name"] for r in rows]))


def trial(blob, sequence, indices, kind, schedule, smoke=False):
    key = digest(blob)
    c = time.process_time()
    sess = open_session(blob)
    create = time.process_time() - c
    assert {q.name for q in sess.get_inputs()} == {"input_ids", "attention_mask", "token_type_ids"}
    assert all(q.type == "tensor(int64)" for q in sess.get_inputs())
    assert len(sess.get_outputs()) == 1 and sess.get_outputs()[0].name == "logits"
    first = sess.run(None, sequence[0][1])[0]
    active = profile(sess)
    assert np.isfinite(first).all()
    n = sum(len(ids) for ids, _ in sequence)
    values = np.full(n, np.nan, dtype=float)
    cpu = wall = 0.0
    for j, (ids, feed) in enumerate(sequence):
        t, c = time.monotonic(), time.process_time()
        out = sess.run(None, feed)[0]
        cpu += time.process_time() - c
        wall += time.monotonic() - t
        assert out.shape == (len(ids), 1) and np.isfinite(out).all()
        if j == 0:
            repeat = float(np.max(np.abs(out - first)))
        values[ids] = out[:, 0]
    assert np.isfinite(values).all()
    del sess
    gc.collect()
    return dict(
        model_sha256=key,
        bytes=len(blob),
        indices=indices,
        intervention=kind,
        schedule=schedule,
        values=None if smoke else values.tolist(),
        profile=active,
        create_cpu=create,
        run_cpu=cpu,
        run_wall=wall,
        repeat_max=repeat,
    )


def smoke():
    print("Technical validation with no reported scores.", flush=True)
    metadata = machine()
    inputs, info = encode("cal", cache=False)
    sequences = {k: batches(inputs, info, k, False) for k in ("A", "B", "S")}
    assert len({stat["rows_sha256"] for _, stat in sequences.values()}) == 1
    seq, _ = batches(inputs, info, "A", True)
    packet = seq[:1]
    fp = fetch("fp32", cache=False)
    print("Verified FP32", len(fp), flush=True)
    fp_result = trial(fp, packet, [], "none", "A", smoke=True)
    assert fp_result["values"] is None
    quant = fetch("u8", cache=False)
    print("Verified U8", len(quant), flush=True)
    models = Variants(quant, fp)
    del fp
    print(
        "Verified projections",
        len(models.details),
        "max quantization units",
        max(d["max_quantization_units"] for d in models.details),
        flush=True,
    )
    for indices, kind in [
        ([], "none"),
        ([0], "both"),
        ([4, 5], "activation"),
        ([1, 4], "weight"),
        ([72, 73], "both"),
    ]:
        blob = quant if not indices else models.variant(indices, kind)
        test = trial(blob, packet, indices, kind, "A", smoke=True)
        assert test["values"] is None
        print("Verified", indices, kind, len(blob), "bytes", flush=True)
        del blob
    print(
        "Completed technical checks, no scores retained.",
        round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "MiB",
        flush=True,
    )


def save(name, obj):
    tmp = Path(name + ".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")))
    tmp.replace(name)


def read(name):
    return json.loads(Path(name).read_text())


def work(stage, worker, count):
    assert stage in ("cal", "test") and 0 <= worker < count
    start = time.monotonic()
    host = machine()
    items, info = encode(stage)
    cal = stage == "cal"
    if cal:
        jobs = [("fp32", "fp32", [], "none", "A"), ("u8", "u8", [], "none", "A")]
        jobs.extend((str(k), "mixed", [k], "both", "A") for k in range(N_PROJECTIONS))
        assert len(items) == CAL
    else:
        jobs = experiments(read("choice.json"))
        assert len(items) == NTEST
    schedules = ("A",) if cal else ("A", "B", "S")
    feeds = {}
    layouts = {}
    for s in schedules:
        feeds[s], layouts[s] = batches(items, info, s, cal)
    assert len({x["rows_sha256"] for x in layouts.values()}) == 1
    if not cal:
        assert layouts["A"]["widths"] == layouts["B"]["widths"]
    results = {}
    todo = jobs[worker::count]
    # Direct exports are run before any graph replacements are loaded.
    todo = sorted(todo, key=lambda t: t[1] == "mixed")
    print(stage, worker, "started", len(todo), "settings", flush=True)
    family_cache = {}
    variants = None
    for name, family, indices, kind, schedule in todo:
        t = time.monotonic()
        if family in ("u8", "fp32"):
            if family not in family_cache:
                family_cache[family] = fetch(family)
            blob = family_cache[family]
        else:
            assert family == "mixed"
            if variants is None:
                for f in ("u8", "fp32"):
                    if f not in family_cache:
                        family_cache[f] = fetch(f)
                variants = Variants(family_cache["u8"], family_cache["fp32"])
                del family_cache["fp32"]
                gc.collect()
            blob = variants.variant(indices, kind)
        d = trial(blob, feeds[schedule], indices, kind, schedule)
        del blob
        results[name] = d
        print(
            stage,
            worker,
            "finished",
            name,
            len(d["values"]),
            "rows",
            round(time.monotonic() - t, 1),
            "s",
            round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "MiB",
            flush=True,
        )
    assert variants is not None
    status = dict(
        rows=info,
        layouts=layouts,
        host=host,
        projections=variants.details,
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
        choice = decide(results, same["projections"])
        save("choice.json", choice)
        print("Fixed two projections without labels.", flush=True)
    else:
        expected = {j[0] for j in experiments(read("choice.json"))}
        assert set(results) == expected
    save(stage + ".json", dict(**same, results=results, workers=stats))


def setup():
    print("Runtime", machine()["versions"], flush=True)
    for k in ASSETS:
        b = fetch(k)
        print("Verified", k, len(b), "bytes", flush=True)
        del b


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
