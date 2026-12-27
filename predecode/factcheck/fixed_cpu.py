"""Transfer the F projection pair to a second CPU using exclusively the U8 export.

This worker loads only the QNLI input columns, reassembles two frozen ONNX
graphs and records both sets of logits without access to the labels of G.
Uses two simultaneous single-threaded CPU sessions in strict sequence.
"""

import argparse
from datetime import datetime, timezone
import gc
import gzip
import json
import math
from pathlib import Path
import resource
import time

from quant_engine import inputs, metadata
from batch_common import checksum, digest
from batch_engine import fetch
from fixed_rules import schedule
from restore_u8 import Conversion

import numpy as np
import onnxruntime as ort

OUT = Path("cache/fixed")


def create(blob):
    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for name in ("intra_op", "inter_op"):
        cfg.add_session_config_entry("session." + name + ".allow_spinning", "0")
    start = time.process_time()
    model = ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])
    cost = time.process_time() - start
    assert {q.name for q in model.get_inputs()} == {"input_ids", "attention_mask", "token_type_ids"}
    assert all(t.type == "tensor(int64)" for t in model.get_inputs())
    assert len(model.get_outputs()) == 1 and model.get_outputs()[0].name == "logits"
    info = dict(model_sha256=digest(blob), bytes=len(blob), create_cpu=cost)
    return model, info


def ensure_locked():
    for path in ("fixed_code.sha256", "fixed_plan.sha256", "quant_code.sha256", "quant_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    rules = json.loads(Path("fixed_thresholds.json").read_text())
    assert rules["groups"] == [53, 59]
    return rules["groups"]


def run(deadline):
    start = time.monotonic()
    keys = ("u8", "pair")
    groups = ensure_locked()
    host = metadata()
    host["hashes"].update({p: digest(Path(p).read_bytes()) for p in ("fixed_cpu.py", "fixed_rules.py")})
    data, feeds, layouts = inputs("test", cache=False)
    packets = feeds["A"]
    assert len(packets) == 128
    del feeds
    factory = Conversion(fetch("u8", False))
    selected = [factory.groups[i] for i in groups]
    expected = [f"/electra/encoder/layer.{i}/output/dense/MatMul_quant" for i in (8, 9)]
    assert [g["products"] for g in selected] == [[name] for name in expected]
    models = {}
    results = {}
    for name in keys:
        blob = factory.blob if name == "u8" else factory.variant(groups, validate=True)
        models[name], results[name] = create(blob)
        del blob
    del factory
    gc.collect()
    order = schedule()
    assert sorted(order) == list(range(128))

    def predict(k, j):
        indices, arrays = packets[j]
        assert list(indices) == list(range(8 * j, 8 * j + 8))
        t = time.process_time()
        out = models[k].run(None, arrays)[0]
        cost = time.process_time() - t
        assert out.shape == (8, 1) and np.isfinite(out).all()
        return out[:, 0].astype(float).tolist(), cost

    warm = {k: predict(k, order[0])[0] for k in keys}
    observed = []
    print("Beginning matched packets from two models.", flush=True)
    for t, j in enumerate(order):
        observed.append({k: predict(k, j) for k in (keys if t % 2 == 0 else keys[::-1])})
        if len(observed) % 8 == 0:
            print(
                "Packets",
                len(observed),
                "/",
                len(order),
                "elapsed",
                round(time.monotonic() - start, 1),
                "s, peak RSS",
                round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
                "MiB",
                flush=True,
            )
        if deadline and datetime.now(timezone.utc) >= deadline:
            if len(observed) < 64:
                raise RuntimeError("Not enough completed packets to analyze")
            if len(observed) == 128:
                observed = observed[:64]
            break
    used = 128 if len(observed) == 128 else 64
    chosen = order[:used]
    rows = [8 * j + i for j in chosen for i in range(8)]
    for key in keys:
        assert warm[key] == observed[0][key][0] == predict(key, order[0])[0]
        results[key].update(
            values=[v for r in observed[:used] for v in r[key][0]],
            run_cpu=math.fsum(r[key][1] for r in observed[:used]),
            repeat_max=0.0,
        )
    return dict(
        host=host,
        rows=data,
        layout=layouts["A"],
        profiles=results,
        groups=selected,
        packets=chosen,
        row_indices=rows,
        elapsed=time.monotonic() - start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        restricted=used == 64,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deadline", type=datetime.fromisoformat, help="optional ISO deadline with explicit UTC offset"
    )
    args = parser.parse_args()
    if args.deadline and args.deadline.tzinfo is None:
        parser.error("please include a UTC offset")
    if not __debug__:
        parser.error("run without -O")
    data = run(args.deadline)
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    dest = OUT / "fixed.json.gz"
    dest.write_bytes(gzip.compress(payload, compresslevel=5, mtime=0))
    print("Completed", len(data["row_indices"]), "paired rows", digest(dest.read_bytes()), flush=True)


if __name__ == "__main__":
    main()
