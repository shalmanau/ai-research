"""Convert cross-encoder/qnli-electra-base U8 to the exact two-channel K graph.

Python 3.11+, numpy, onnx==1.20.1. No inference or retraining. Local conversion
by default. Use --download to fetch only the pinned public U8 model into memory.
No existing output is replaced. Validate thresholds on your own labelled data.
The model is specific to QNLI. It is not a general factuality checker.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import onnx
from onnx import helper, numpy_helper

URL = "https://huggingface.co/cross-encoder/qnli-electra-base/resolve/c7dea87c98b2269a935686c31336e97e837cbbeb/onnx/model_quint8_avx2.onnx"
CHOSEN = {"53": [573], "59": [1427]}
OUTPUT_SHA256 = "2644bdfa256755179a28f266994808531cfd7120246738f788440259b4dab253"
OUTPUT_BYTES = 110812217
EXPECTED = "06b08fd2c1eaca66567ce68a9086f40e8784f5bc77de113ac90aa89e24f0ea16"
SIZE = 110780501


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Conversion:
    def __init__(self, blob):
        if len(blob) != SIZE or digest(blob) != EXPECTED:
            raise ValueError("the input is not the pinned U8 ELECTRA file")
        self.blob = blob
        model = onnx.load_model_from_string(blob)
        assert model.opset_import[0].version == 11
        g = model.graph
        weights = {v.name: v for v in g.initializer}
        producers = {s: i for i, n in enumerate(g.node) for s in n.output}
        users = {}
        for i, n in enumerate(g.node):
            for x in n.input:
                users.setdefault(x, []).append(i)

        def unique(x):
            (idx,) = users[x]
            return idx

        def qsource(x, z):
            node = g.node[producers[x]]
            assert node.op_type == "DynamicQuantizeLinear"
            assert node.output[0] == x and node.output[2] == z
            return node.input[0], node.output[1]

        grouped = {}
        self.weights = {}
        for node in g.node:
            if node.op_type != "MatMulInteger":
                continue
            a, b, za, zb = node.input
            x, sa = qsource(a, za)
            shape = None
            if b in weights:
                category = "constant"
                sb = b.removesuffix("_quantized") + "_scale"
                assert zb == b.removesuffix("_quantized") + "_zero_point"
                shape = list(weights[b].dims)
                assert list(weights[sb].dims) == list(weights[zb].dims) == [shape[1]]
                assert weights[sb].data_type == onnx.TensorProto.FLOAT
                assert weights[zb].data_type == weights[b].data_type == onnx.TensorProto.UINT8
                self.weights[b] = shape
                second = b
                key = (a, category)
            else:
                second, sb = qsource(b, zb)
                if node.name.endswith("/attention/self/MatMul_quant"):
                    category = "qk"
                else:
                    assert node.name.endswith("/attention/self/MatMul_1_quant")
                    category = "av"
                key = (a, b)
            cast = g.node[unique(node.output[0])]
            pos = unique(cast.output[0])
            mul = g.node[pos]
            assert cast.op_type == "Cast" and mul.op_type == "Mul" and mul.input[0] == cast.output[0]
            prod = g.node[producers[mul.input[1]]]
            assert prod.op_type == "Mul" and list(prod.input) == [sa, sb]
            grouped.setdefault(key, []).append(
                dict(
                    x=x,
                    y=second,
                    zero=zb,
                    scale=sb,
                    category=category,
                    shape=shape,
                    name=node.name,
                    pos=pos,
                    out=mul.output[0],
                )
            )
        self.entries = list(grouped.values())
        self.groups = []
        for i, entries in enumerate(self.entries):
            category = entries[0]["category"]
            shape = entries[0]["shape"]
            assert all(e["category"] == category and e["shape"] == shape for e in entries)
            if len(entries) == 3:
                assert category == "constant" and shape == [768, 768]
                assert all(
                    t in e["name"] for t, e in zip(("/query/", "/key/", "/value/"), entries, strict=True)
                )
                signature = "qkv:3x768x768"
            else:
                assert len(entries) == 1
                signature = (
                    category if shape is None else category + ":" + str(shape[0]) + "x" + str(shape[1])
                )
            self.groups.append(
                dict(index=i, category=category, signature=signature, products=[e["name"] for e in entries])
            )
        assert len(self.groups) == 74 and len(self.weights) == 74
        assert sum(len(v) for v in self.entries) == 98
        assert sum(g["category"] == "constant" for g in self.groups) == 50
        assert sum(g["signature"] == "qkv:3x768x768" for g in self.groups) == 12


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

def load_source(path):
    if path:
        if not path.is_file() or path.stat().st_size != SIZE:
            raise ValueError(f"expected a {SIZE}-byte local U8 file")
        return path.read_bytes()
    with urlopen(URL, timeout=180) as response:
        return response.read(SIZE + 1)


def publish(path, data):
    if len(data) != OUTPUT_BYTES or digest(data) != OUTPUT_SHA256:
        raise ValueError("unexpected converted graph, check onnx and numpy versions")
    # A same-filesystem hard link publishes a complete file exclusively, even
    # if another process creates the destination while conversion is running.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".electra-") as directory:
        temporary = Path(directory) / "checked.onnx"
        with temporary.open("xb") as f:
            if f.write(data) != OUTPUT_BYTES:
                raise OSError("incomplete write")
            f.flush()
            os.fsync(f.fileno())
        with temporary.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != OUTPUT_SHA256:
                raise OSError("output verification failed")
        os.link(temporary, path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, nargs="?", help="local model_quint8_avx2.onnx")
    parser.add_argument("output", type=Path, help="new .onnx file in an existing folder")
    parser.add_argument("--download", action="store_true", help="use the pinned public export instead")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so graph checks are active")
    if (args.source is None) != args.download:
        parser.error("specify either a local source file or --download")
    if args.output.is_symlink() or args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")
    if args.output.suffix.lower() != ".onnx":
        parser.error("choose an output ending in .onnx")
    try:
        # Conversion verifies the exact SHA-256 and length before ONNX parsing.
        factory = Conversion(load_source(args.source))
        data = variant(factory, CHOSEN)
        publish(args.output, data)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            dict(
                source_sha256=EXPECTED,
                output_sha256=OUTPUT_SHA256,
                bytes=len(data),
                channels=CHOSEN,
                output=str(args.output),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
