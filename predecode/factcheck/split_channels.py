"""Move selected input channels to a small float branch in one pinned QNLI U8 graph.

Local files only, no original FP32 weights required. The channel list is specific
to the export identified in restore_u8.py. Validate on your own calibration set.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
from restore_u8 import Conversion, digest

GROUPS = (53, 59)
WIDTH = 3072


def names(factory):
    result = []
    for i, layer in zip(GROUPS, (8, 9), strict=True):
        expect = f"/electra/encoder/layer.{layer}/output/dense/MatMul_quant"
        (entry,) = factory.entries[i]
        assert entry["name"] == expect and entry["shape"] == [WIDTH, 768]
        result.append(entry)
    return result


def selection(maxima):
    output = {k: {} for k in ("one", "control", "eight")}
    for i in GROUPS:
        values = maxima[str(i)]
        assert len(values) == WIDTH and np.isfinite(values).all() and min(values) >= 0
        order = sorted(range(WIDTH), key=lambda j: (-values[j], j))
        chosen = min(order[8:], key=lambda j: digest(f"control|{i}|{j}".encode()))
        output["one"][str(i)] = order[:1]
        output["eight"][str(i)] = order[:8]
        output["control"][str(i)] = [chosen]
    return output


def variant(factory, chosen):
    entries = names(factory)
    assert set(chosen) == {"53", "59"}
    model = onnx.load_model_from_string(factory.blob)
    g = model.graph
    init = {p.name: p for p in g.initializer}
    for idx, entry in zip(GROUPS, entries, strict=True):
        axes = chosen[str(idx)]
        assert 1 <= len(axes) <= 8 and len(set(axes)) == len(axes)
        assert all(type(j) == int and 0 <= j < WIDTH for j in axes)
        x, y = entry["x"], entry["out"]
        stem = f"channel_{idx}_"
        w, s, z = (numpy_helper.to_array(init[entry[k]]) for k in ("y", "scale", "zero"))
        assert w.dtype == z.dtype == np.uint8 and s.dtype == np.float32
        assert w.shape == (WIDTH, 768) and s.shape == z.shape == (768,)
        branch = (w[axes].astype(np.float32) - z) * s
        mask = np.ones(WIDTH, np.float32)
        mask[axes] = 0
        indices = np.asarray(axes, np.int64)
        for key, data in (("mask", mask), ("axes", indices), ("rows", branch)):
            g.initializer.append(numpy_helper.from_array(data, name=stem + key))
        (qpos,) = [
            j for j, n in enumerate(g.node) if n.op_type == "DynamicQuantizeLinear" and n.input[0] == x
        ]
        q = g.node[qpos]
        assert len([n for n in g.node if q.output[0] in n.input]) == 1
        g.node[qpos].input[0] = stem + "masked"
        g.node.insert(
            qpos, helper.make_node("Mul", [x, stem + "mask"], [stem + "masked"], name=stem + "mask_input")
        )
        (pos,) = [j for j, n in enumerate(g.node) if n.output[0] == y]
        assert pos > qpos and g.node[pos].op_type == "Mul"
        g.node[pos].output[0] = stem + "remaining"
        injected = [
            helper.make_node("Gather", [x, stem + "axes"], [stem + "x"], name=stem + "take", axis=-1),
            helper.make_node("MatMul", [stem + "x", stem + "rows"], [stem + "branch"], name=stem + "dot"),
            helper.make_node("Add", [stem + "remaining", stem + "branch"], [y], name=stem + "combine"),
        ]
        for j, node in enumerate(injected):
            g.node.insert(pos + 1 + j, node)
    assert sum(n.op_type == "MatMulInteger" for n in g.node) == 98
    assert sum(n.op_type == "DynamicQuantizeLinear" for n in g.node) == 98
    assert sum(n.op_type == "MatMul" for n in g.node) == 2
    onnx.checker.check_model(model)
    return model.SerializeToString()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("one", "control", "eight"), default="one")
    parser.add_argument(
        "--selection", type=Path, default=Path(__file__).with_name("channel_results") / "selection.json"
    )
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("run without -O and choose a new output file")
    spec = json.loads(args.selection.read_text())
    factory = Conversion(args.source.read_bytes())
    assert digest(factory.blob) == spec["source"]
    choice = spec["choices"][args.mode]
    data = variant(factory, choice)
    with args.output.open("xb") as f:
        f.write(data)
    print(json.dumps(dict(output_sha256=digest(data), bytes=len(data), channels=choice), sort_keys=True))


if __name__ == "__main__":
    main()
