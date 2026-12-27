"""Rebuild one pinned QNLI ELECTRA U8 export without selected activation quantizers.

Local model conversion only, no network. Use Python 3.11+ and onnx==1.20.1.
Requires the official model_quint8_avx2.onnx from cross-encoder/qnli-electra-base
revision c7dea87c98b2269a935686c31336e97e837cbbeb. The input file is verified.
All original quantized matrices remain quantized in the file. The runtime
may unpack them to float during graph optimization and use more RAM.
The output path must be new. Validate the result against your own examples.
"""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import helper

EXPECTED = "06b08fd2c1eaca66567ce68a9086f40e8784f5bc77de113ac90aa89e24f0ea16"
SIZE = 110780501


def digest(b):
    return hashlib.sha256(b).hexdigest()


def prune(g):
    required = {v.name for v in g.output}
    for i in range(len(g.node) - 1, -1, -1):
        node = g.node[i]
        if required.intersection(node.output):
            required.update(node.input)
        else:
            del g.node[i]
    for i in range(len(g.initializer) - 1, -1, -1):
        if g.initializer[i].name not in required:
            del g.initializer[i]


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

    def variant(self, indices, validate=False):
        if (
            not indices
            or len(set(indices)) != len(indices)
            or any(type(i) is not int or i < 0 or i >= 74 for i in indices)
        ):
            raise ValueError("specify distinct group IDs from 0 to 73")
        entries = [e for i in indices for e in self.entries[i]]
        model = onnx.load_model_from_string(self.blob)
        g = model.graph
        for e in sorted(entries, key=lambda r: r["pos"], reverse=True):
            pos = e["pos"]
            assert g.node[pos].output[0] == e["out"]
            base = f"u8replay_{pos}_"
            second = e["y"]
            new = []
            if e["category"] == "constant":
                for var, src in (("codes", second), ("zero", e["zero"])):
                    new.append(
                        helper.make_node(
                            "Cast", [src], [base + var], name=base + var + "_cast", to=onnx.TensorProto.FLOAT
                        )
                    )
                new.append(
                    helper.make_node(
                        "Sub", [base + "codes", base + "zero"], [base + "centered"], name=base + "sub"
                    )
                )
                second = base + "weight"
                new.append(
                    helper.make_node("Mul", [base + "centered", e["scale"]], [second], name=base + "mul")
                )
            g.node[pos].CopyFrom(
                helper.make_node("MatMul", [e["x"], second], [e["out"]], name=base + "product")
            )
            for k, extra in enumerate(new):
                g.node.insert(pos + k, extra)
        prune(g)
        assert sum(n.op_type == "MatMulInteger" for n in g.node) == 98 - len(entries)
        assert sum(n.op_type == "MatMul" for n in g.node) == len(entries)
        expected_dynamic = 98 - sum(1 if self.groups[i]["category"] == "constant" else 2 for i in indices)
        assert sum(n.op_type == "DynamicQuantizeLinear" for n in g.node) == expected_dynamic
        init = {v.name: v for v in g.initializer}
        for name, shape in self.weights.items():
            assert list(init[name].dims) == shape and init[name].data_type == onnx.TensorProto.UINT8
        if validate:
            onnx.checker.check_model(model)
        return model.SerializeToString()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="new local ONNX path")
    parser.add_argument(
        "--groups",
        default="all",
        help="all, constants, attention, qk, av or a comma-separated list of group IDs",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so graph checks are active")
    if args.output.exists():
        parser.error("choose a new output file")
    conversion = Conversion(args.source.read_bytes())
    cats = {
        "all": {"constant", "qk", "av"},
        "constants": {"constant"},
        "attention": {"qk", "av"},
        "qk": {"qk"},
        "av": {"av"},
    }
    if args.groups in cats:
        chosen = [g["index"] for g in conversion.groups if g["category"] in cats[args.groups]]
    else:
        chosen = [int(x) for x in args.groups.split(",")]
    blob = conversion.variant(chosen, validate=True)
    with args.output.open("xb") as f:
        f.write(blob)
    print(
        json.dumps(
            dict(source_sha256=EXPECTED, output_sha256=digest(blob), bytes=len(blob), groups=chosen),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
