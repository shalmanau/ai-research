"""Crossed ablations of output contribution and activation range on a fixed ELECTRA U8 graph."""

import gc
import json
from pathlib import Path
import resource
import sys
import time

from batch_common import digest
from batch_engine import fetch, read, save
from quant_engine import metadata, inputs
from split_channels import Conversion, GROUPS, names, variant

import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort

MODES = ("u8", "pair", "narrow_keep", "narrow_drop", "wide_keep", "wide_drop")
CHOSEN = {"53": [573], "59": [1427]}
EXPECTED_ONE = "2644bdfa256755179a28f266994808531cfd7120246738f788440259b4dab253"
EXPECTED_PAIR = "3372ac14e6ed0f38f0b502c115ce3daad5076e2a0a7b6602a6d107f3cb30e673"


def host_info():
    h = metadata()
    for name in ("factor_engine.py", "split_channels.py"):
        h["hashes"][name] = digest(Path(name).read_bytes())
    return h


def construct(factory, mode):
    assert mode in MODES
    if mode == "u8":
        return factory.blob
    if mode == "pair":
        data = factory.variant(list(GROUPS), validate=True)
        assert digest(data) == EXPECTED_PAIR
        return data
    data = variant(factory, CHOSEN)
    assert digest(data) == EXPECTED_ONE
    if mode == "narrow_keep":
        return data
    model = onnx.load_model_from_string(data)
    g = model.graph
    init = {p.name: p for p in g.initializer}
    for i, entry in zip(GROUPS, names(factory), strict=True):
        (k,) = CHOSEN[str(i)]
        stem = f"channel_{i}_"
        mask = numpy_helper.to_array(init[stem + "mask"]).copy()
        branch = numpy_helper.to_array(init[stem + "rows"]).copy()
        w, s, z = (numpy_helper.to_array(init[entry[t]]).copy() for t in ("y", "scale", "zero"))
        assert w.dtype == z.dtype == np.uint8 and branch.dtype == np.float32
        assert np.array_equal((w[[k]].astype(np.float32) - z) * s, branch)
        assert mask[k] == 0 and int(mask.sum()) == 3071
        if mode.startswith("wide"):
            mask[k] = 1
            w[k] = z
            for key, arr in ((stem + "mask", mask), (entry["y"], w)):
                init[key].CopyFrom(numpy_helper.from_array(arr, name=key))
        if mode.endswith("drop"):
            key = stem + "rows"
            init[key].CopyFrom(numpy_helper.from_array(np.zeros_like(branch), name=key))
        assert np.any(numpy_helper.to_array(init[stem + "rows"])) == mode.endswith("keep")
        assert bool(numpy_helper.to_array(init[stem + "mask"])[k]) == mode.startswith("wide")
        assert np.all(numpy_helper.to_array(init[entry["y"]])[k] == z) == mode.startswith("wide")
    assert sum(n.op_type == "MatMulInteger" for n in g.node) == 98
    onnx.checker.check_model(model)
    result = model.SerializeToString()
    assert len(result) == len(data)
    return result


def create(blob):
    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for target in ("inter_op", "intra_op"):
        cfg.add_session_config_entry("session." + target + ".allow_spinning", "0")
    t = time.process_time()
    model = ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])
    c = time.process_time() - t
    assert {q.name for q in model.get_inputs()} == {"input_ids", "attention_mask", "token_type_ids"}
    assert all(t.type == "tensor(int64)" for t in model.get_inputs())
    assert len(model.get_outputs()) == 1 and model.get_outputs()[0].name == "logits"
    return model, dict(bytes=len(blob), model_sha256=digest(blob), create_cpu=c)


def smoke():
    print("Technical run without labels or retained outputs.", flush=True)
    _, feeds, _ = inputs("cal", cache=False)
    feed = feeds["A"][0][1]
    factory = Conversion(fetch("u8", False))
    for mode in MODES:
        model, info = create(construct(factory, mode))
        out = model.run(None, feed)[0]
        assert out.shape == (8, 1) and np.isfinite(out).all()
        assert np.array_equal(model.run(None, feed)[0], out)
        print(mode, info["bytes"], info["model_sha256"], flush=True)
        del out, model
        gc.collect()
    print(
        "Technical run complete. Peak MiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        flush=True,
    )


def schedule(worker, count):
    tasks = [(p, i) for i in range(128) for p in ("A", "B")]
    tasks = sorted(tasks, key=lambda t: digest(f"order|{t[0]}|{t[1]}".encode()))
    return tasks[worker::count]


def work(worker, count):
    start = time.monotonic()
    host = host_info()
    rows, feeds, layouts = inputs("test")
    factory = Conversion(fetch("u8"))
    models = {}
    results = {}
    for mode in MODES:
        model, meta = create(construct(factory, mode))
        results[mode] = meta
        models[mode] = model
    del factory
    gc.collect()
    tasks = schedule(worker, count)

    def predict(k, side, packet):
        indices, arrays = feeds[side][packet]
        t = time.process_time()
        out = models[k].run(None, arrays)[0]
        c = time.process_time() - t
        assert out.shape == (8, 1) and np.isfinite(out).all()
        return dict(values=out[:, 0].astype(float).tolist(), cpu=c)

    warm = {m: predict(m, *tasks[0])["values"] for m in MODES}
    records = []
    for j, (side, index) in enumerate(tasks):
        order = sorted(MODES, key=lambda k: digest(f"{side}|{index}|{k}".encode()))
        observed = {k: predict(k, side, index) for k in order}
        if j == 0:
            assert all(observed[k]["values"] == warm[k] for k in MODES)
        records.append(dict(grouping=side, index=index, order=order, outputs=observed))
        if (j + 1) % 10 == 0 or j + 1 == len(tasks):
            print(
                "worker",
                worker,
                "packets",
                j + 1,
                "/",
                len(tasks),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
    assert all(predict(k, *tasks[0])["values"] == warm[k] for k in MODES)
    save(
        str(worker) + ".json",
        dict(
            host=host,
            rows=rows,
            layouts=layouts,
            worker=worker,
            models=results,
            elapsed=time.monotonic() - start,
            peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            records=records,
        ),
    )


def collect(count):
    data = [read(str(i) + ".json") for i in range(count)]
    common = {}
    for key in ("host", "rows", "layouts"):
        assert all(w[key] == data[0][key] for w in data)
        common[key] = data[0][key]
        for w in data:
            del w[key]
    for i, w in enumerate(data):
        assert [(r["grouping"], r["index"]) for r in w["records"]] == schedule(i, count)
        for k, r in w["models"].items():
            assert r["model_sha256"] == data[0]["models"][k]["model_sha256"]
    assert sum(len(w["records"]) for w in data) == 256
    save("result.json", dict(**common, workers=data, chosen=CHOSEN))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    cmd = sys.argv[1]
    if cmd == "smoke":
        smoke()
    elif cmd == "setup":
        print(host_info()["versions"], flush=True)
        for k in ("dataset", "tokenizer", "u8"):
            print(k, len(fetch(k)), "bytes, SHA-256 verified.", flush=True)
    elif cmd == "work":
        work(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "collect":
        collect(int(sys.argv[2]))
    else:
        raise ValueError(cmd)
