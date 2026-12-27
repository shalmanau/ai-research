"""One-thread, label-blind calibration and transfer of selected activation channels."""

import argparse
import gc
import gzip
import json
from pathlib import Path
import resource
import time
from batch_common import digest
from batch_engine import fetch
from activation_cpu import inputs as activation_inputs, session, rows
from quant_engine import inputs as qnli_inputs, metadata
from fixed_cpu import create
from fixed_rules import schedule
from split_channels import GROUPS, WIDTH, Conversion, names, selection, variant
import numpy as np
import onnx
from onnx import helper

DEST = Path("cache/channel")
METHODS = ("one", "control", "eight")


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(path, data):
    payload = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    file = DEST / (path + ".json.gz")
    file.write_bytes(gzip.compress(payload, compresslevel=5, mtime=0))
    print(path, digest(file.read_bytes()), flush=True)


def calibrate(factory):
    previous = read(Path("cache/activation/measurement.json.gz"))
    info, layout, packets = activation_inputs()
    assert info == previous["rows"] and layout == previous["layout"]
    specs = names(factory)
    model = onnx.load_model_from_string(factory.blob)
    maxima = {}
    for s, idx in zip(specs, GROUPS, strict=True):
        model.graph.output.append(helper.make_tensor_value_info(s["x"], onnx.TensorProto.FLOAT, None))
        maxima[str(idx)] = np.zeros(WIDTH, np.float32)
    runner = session(model.SerializeToString())
    del model
    t = time.process_time()
    for _, a in packets:
        values = runner.run(None, a)
        assert len(values) == 3
        mask = a["attention_mask"].astype(bool)
        for v, idx in zip(values[1:], GROUPS, strict=True):
            values2 = rows(v, mask)
            assert values2.shape == (mask.sum(), WIDTH) and np.isfinite(values2).all()
            maxima[str(idx)] = np.maximum(maxima[str(idx)], np.abs(values2).max(0))
    cpu = time.process_time() - t
    values = {k: v.astype(float).tolist() for k, v in maxima.items()}
    cal = dict(
        maxima=values,
        choices=selection(values),
        cpu=cpu,
        source=digest(factory.blob),
        layout=layout,
        rows=info,
    )
    save("cal", cal)
    return cal


def run_trial(kind, factory, cal, packets, host, info, layout):
    start = time.monotonic()
    t = time.process_time()
    blob = variant(factory, cal["choices"][kind])
    conversion = time.process_time() - t
    graph, record = create(blob)
    del blob
    gc.collect()
    order = schedule()

    def predict(k):
        ids, arrays = packets[k]
        assert list(ids) == list(range(k * 8, k * 8 + 8))
        t = time.process_time()
        out = graph.run(None, arrays)[0]
        cost = time.process_time() - t
        assert out.shape == (8, 1) and np.isfinite(out).all()
        return out[:, 0].astype(float).tolist(), cost

    warm = predict(order[0])[0]
    scores = [None] * 1024
    cpu = 0.0
    for j, k in enumerate(order):
        out, c = predict(k)
        cpu += c
        scores[k * 8 : k * 8 + 8] = out
        if j == 0:
            assert out == warm
        if (j + 1) % 16 == 0:
            print(
                kind,
                j + 1,
                "/",
                len(order),
                "batches",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    assert None not in scores and warm == predict(order[0])[0]
    save(
        kind,
        dict(
            mode=kind,
            host=host,
            rows=info,
            layout=layout,
            order=order,
            source=cal["source"],
            selected=cal["choices"][kind],
            scores=scores,
            run_cpu=cpu,
            conversion_cpu=conversion,
            elapsed=time.monotonic() - start,
            peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            **record
        ),
    )


def run(mode):
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for path in (
        "channel_plan.sha256",
        "channel_code.sha256",
        "activation_code.sha256",
        "fixed_code.sha256",
        "fixed_local.sha256",
        "quant_code.sha256",
    ):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    DEST.mkdir(parents=True, exist_ok=True)
    host = metadata()
    host["hashes"].update(
        {p: digest(Path(p).read_bytes()) for p in ("split_channels.py", "channel_cpu.py")}
    )
    factory = Conversion(fetch("u8", False))
    if mode in ("full", "cal"):
        cal = calibrate(factory)
        if mode == "cal":
            return
    else:
        cal = read(DEST / "cal.json.gz")
    assert cal["choices"] == selection(cal["maxima"]) and cal["source"] == digest(factory.blob)
    data, feeds, layouts = qnli_inputs("test", cache=False)
    check = read(Path("fixed_results/raw.json.gz"))
    assert check["rows"] == data and check["layout"] == layouts["A"] and check["packets"] == schedule()
    del check
    gc.collect()
    for k in (METHODS if mode == "full" else [mode]):
        run_trial(k, factory, cal, feeds["A"], host, data, layouts["A"])
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "cal", *METHODS), default="full")
    run(parser.parse_args().mode)
