"""Find extreme activation channels in the pinned QNLI ELECTRA U8 graph.

Local files only. Pass the original model and tokenizer.json from the same
revision as restore_u8.py. Uses 32 built-in fictional pairs or exactly 32
JSONL records {"text":"question", "pair":"candidate"}. Reports only aggregate
statistics. The screen was designed after observing this particular model.
It does not certify performance, or make changes to any model files.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import time

for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from check_model import feed, prepare
from restore_u8 import Conversion, digest
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort
from tokenizers import Tokenizer

TOKENIZER = "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"


def fiction():
    sets = [
        (
            "When does the library close?",
            [
                "The reading room closes at six.",
                "The librarian ordered ten dictionaries.",
                "A shelf holds a map.",
                "There is a library in the next town.",
            ],
        ),
        (
            "Who repaired the telescope?",
            [
                "Clouds covered the observatory.",
                "Mira replaced the broken mirror.",
                "The telescope is old.",
                "No one was in the dome yesterday.",
            ],
        ),
        (
            "Where is the market?",
            [
                "A bus leaves every hour.",
                "The stalls are on River Street.",
                "Apples cost less on Sundays.",
                "The map is blue.",
            ],
        ),
        (
            "How many boats entered the race?",
            [
                "One boat lost its sail.",
                "Eight crews sailed across the lake.",
                "A bell rang twice.",
                "The race began in June.",
            ],
        ),
        (
            "What colour is the door?",
            [
                "The new door is green.",
                "The owner saw two keys.",
                "Rain fell at midday.",
                "The hall has white walls.",
            ],
        ),
        (
            "Why was the train delayed?",
            [
                "The engines run on electricity.",
                "Snow blocked the railway near the station.",
                "Two passengers had tickets.",
                "Trains stop here on Fridays.",
            ],
        ),
        (
            "Which animal left tracks in the garden?",
            [
                "A small fox ran through the garden.",
                "The dog was asleep indoors.",
                "Fresh snow covered the road.",
                "A gardener carried a spade.",
            ],
        ),
        (
            "How did Leo reach the island?",
            [
                "He crossed the river by ferry.",
                "They left at dawn.",
                "The island has one school.",
                "Leo packed a notebook.",
            ],
        ),
    ]
    return [(question, s) for question, answers in sets for s in answers]


def packets(pairs, tokblob):
    if digest(tokblob) != TOKENIZER:
        raise ValueError("unrecognized tokenizer.json for this pinned export")
    if (
        len(pairs) != 32
        or len(set(pairs)) != 32
        or any(not isinstance(p, tuple) or len(p) != 2 for p in pairs)
    ):
        raise ValueError("32 distinct text pairs required")
    t = Tokenizer.from_str(tokblob.decode())
    t.no_padding()
    t.enable_truncation(max_length=256)
    assert t.token_to_id("[PAD]") == 0
    data = t.encode_batch(pairs)
    batch = []
    for i, e in enumerate(data):
        assert all(e.attention_mask) and 0 < len(e.ids) == len(e.type_ids) <= 256
        batch.append((i, i, e.ids, e.type_ids))
    batch.sort(key=lambda r: (len(r[2]), r[0]))
    types = {s: np.int64 for s in ("input_ids", "attention_mask", "token_type_ids")}
    return [feed(batch[k : k + 4], 0, types, np) for k in range(0, 32, 4)], sum(
        bool(e.overflowing) for e in data
    )


def session(blob):
    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for target in ("inter_op", "intra_op"):
        opt.add_session_config_entry("session." + target + ".allow_spinning", "0")
    return ort.InferenceSession(blob, sess_options=opt, providers=["CPUExecutionProvider"])


def expand(factory):
    model = onnx.load_model_from_string(factory.blob)
    dql = {q.input[0]: q for q in model.graph.node if q.op_type == "DynamicQuantizeLinear"}
    assert len(model.graph.output) == 1 and model.graph.output[0].name == "logits"
    states = []
    for g, items in zip(factory.groups, factory.entries, strict=True):
        if g["category"] != "constant":
            continue
        x = items[0]["x"]
        q, s, z = dql[x].output
        for key, dtype in (
            (x, onnx.TensorProto.FLOAT),
            (q, onnx.TensorProto.UINT8),
            (s, onnx.TensorProto.FLOAT),
            (z, onnx.TensorProto.UINT8),
        ):
            model.graph.output.append(helper.make_tensor_value_info(key, dtype, None))
        states.append(
            dict(
                group=g["index"],
                product=g["products"][0],
                nonzero=0,
                killed=0,
                step=0.0,
                maxima=np.zeros(items[0]["shape"][0], np.float32),
            )
        )
    assert len(states) == 50 and len(model.graph.output) == 201
    return model.SerializeToString(), states


def update(state, outputs, mask):
    x, q, s, z = outputs
    if x.ndim == 3:
        if x.shape[:2] == mask.shape:
            x, q = x[mask], q[mask]
        else:
            assert x.shape[:2] == (len(mask), 1)
            x, q = x[:, 0], q[:, 0]
    elif x.ndim == 2 and len(x) == mask.size:
        x, q = x[mask.reshape(-1)], q[mask.reshape(-1)]
    else:
        assert x.ndim == 2 and len(x) == len(mask)
    assert x.shape == q.shape and x.shape[1] == len(state["maxima"])
    assert q.dtype == np.uint8 and np.isfinite(x).all()
    active = x != 0
    state["nonzero"] += int(active.sum())
    state["killed"] += int((active & (q == z.item())).sum())
    state["step"] += float(s.item())
    state["maxima"] = np.maximum(state["maxima"], np.abs(x).max(0))


def measure(blob, tokblob, pairs):
    if not __debug__:
        raise RuntimeError("Run without -O.")
    start = time.process_time()
    factory = Conversion(blob)
    feedlist, truncated = packets(pairs, tokblob)
    init = session(blob)
    t = time.process_time()
    logits = [init.run(None, p)[0].copy() for p in feedlist]
    control = time.process_time() - t
    del init
    gc.collect()
    model, states = expand(factory)
    probe = session(model)
    del model
    gc.collect()
    max_delta = 0.0
    changed = 0
    t = time.process_time()
    for inputs, ref in zip(feedlist, logits, strict=True):
        values = probe.run(None, inputs)
        score = values[0]
        assert score.shape == ref.shape == (4, 1) and np.isfinite(score).all() and np.isfinite(ref).all()
        max_delta = max(max_delta, float(np.abs(score - ref).max()))
        changed += int(((score >= 0) != (ref >= 0)).sum())
        mask = inputs["attention_mask"].astype(bool)
        for k, r in enumerate(states):
            update(r, values[1 + 4 * k : 5 + 4 * k], mask)
        del values
    aggregation = time.process_time() - t
    result = []
    for r in states:
        v = r.pop("maxima")
        j, k = np.argsort(-v, kind="stable")[:2].tolist()
        assert v[k] > 0 and r["nonzero"] > 0
        ratio = float(v[j]) / float(v[k])
        rate = r["killed"] / r["nonzero"]
        flag = rate >= 0.90 and ratio >= 10
        result.append(
            dict(
                group=r["group"],
                first_product=r["product"],
                channel=j,
                maximum=float(v[j]),
                runner_up=k,
                second=float(v[k]),
                ratio=ratio,
                step=r["step"] / len(feedlist),
                nonzero=r["nonzero"],
                killed=r["killed"],
                rate=rate,
                flag=flag,
            )
        )
    result.sort(key=lambda r: (-r["rate"], r["group"]))
    return dict(
        model_sha256=digest(blob),
        tokenizer_sha256=TOKENIZER,
        ort=ort.__version__,
        rows=len(pairs),
        truncated=truncated,
        changed=changed,
        max_delta=max_delta,
        stable=(changed == 0 and max_delta <= 0.001),
        control_cpu=control,
        measure_cpu=aggregation,
        total_cpu=time.process_time() - start,
        flagged=[[r["group"], r["channel"]] for r in result if r["flag"]],
        groups=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--pairs", type=Path, help="32 English text pairs in JSONL format")
    args = parser.parse_args()
    pairs = fiction() if args.pairs is None else [x[2] for x in prepare(args.pairs, False)]
    report = measure(args.model.read_bytes(), args.tokenizer.read_bytes(), pairs)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report["stable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
