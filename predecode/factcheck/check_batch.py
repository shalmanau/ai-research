"""Measure changes in the decision for the same text with different batch peers.

Supply a trusted local self-contained ONNX classification model, tokenizer.json
and a multiple of 64 distinct text inputs without labels. Use one JSON object
per line, e.g. {"text": "Good morning."} or {"text": "...", "pair": "..."}.
An optional matching reference model is evaluated on the same input tensors.
Requires Python 3.11+, numpy, onnxruntime, tokenizers and nearby check_model.py.
No network access or file output. All scores are aggregate diagnostics.

Exit 1 means at least one decision changed after all seven peers changed.
Exit 2 means invalid inputs or an unrepeatable run. Exit 0 does not certify
correctness. Only the two tested groupings are compared.

Half the fraction of changes is a lower bound on average binary error with
one fixed true binary label per input and equal weight for both groupings.
Agreement can hide errors. The bound does not apply to a single grouping.
"""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from check_model import encode

BLOCK = 64
SIZE = 8


def prepare(path):
    examples = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            if not isinstance(obj, dict) or set(obj) not in ({"text"}, {"text", "pair"}):
                raise ValueError(f"line {i+1}: unexpected input fields")
            if not all(isinstance(s, str) and s.strip() for s in obj.values()):
                raise ValueError(f"line {i+1}: expected non-empty strings")
            row = (obj["text"], obj["pair"]) if "pair" in obj else obj["text"]
            if row in seen:
                raise ValueError(f"line {i+1}: duplicate example")
            seen.add(row)
            examples.append((i, i, row))
    if len(examples) == 0 or len(examples) % BLOCK:
        raise ValueError("use a non-empty multiple of 64 rows")
    return examples


def packets(lengths, mode):
    if mode not in ("A", "B") or len(lengths) % BLOCK:
        raise ValueError("invalid batch layout")
    for start in range(0, len(lengths), BLOCK):
        width = max(lengths[start : start + BLOCK])
        groups = [[None] * SIZE for _ in range(SIZE)]
        for row in range(BLOCK):
            original_group, slot = divmod(row, SIZE)
            dest = original_group if mode == "A" else (original_group + slot) % SIZE
            groups[dest][slot] = start + row
        for group in groups:
            assert len(group) == SIZE and all(i % SIZE == j for j, i in enumerate(group))
            yield group, width


def stream(rows, mode, pad, types, np):
    lengths = [len(row[2]) for row in rows]
    for group, width in packets(lengths, mode):
        shape = SIZE, width
        arrays = {
            k: np.full(shape, pad if k == "input_ids" else 0, dtype=dtype) for k, dtype in types.items()
        }
        for j, idx in enumerate(group):
            _, _, tokens, segments = rows[idx]
            n = len(tokens)
            arrays["input_ids"][j, :n] = tokens
            arrays["attention_mask"][j, :n] = 1
            if "token_type_ids" in arrays:
                arrays["token_type_ids"][j, :n] = segments
        yield group, arrays


def signed_stream(rows, mode, pad, types, np):
    checksum = hashlib.sha256()
    row_hashes = [None] * len(rows)
    for group, arrays in stream(rows, mode, pad, types, np):
        keys = sorted(arrays)
        for name in keys:
            a = arrays[name]
            checksum.update(str((name, a.shape, a.dtype.str)).encode())
            checksum.update(a.tobytes())
        for j, idx in enumerate(group):
            row_hashes[idx] = hashlib.sha256(b"".join(arrays[k][j].tobytes() for k in keys)).hexdigest()
        yield group, arrays
    if not all(row_hashes):
        raise ValueError("incomplete input coverage")
    ordered = json.dumps(row_hashes, separators=(",", ":")).encode()
    yield None, (checksum.hexdigest(), hashlib.sha256(ordered).hexdigest())


def pair_decision(logits, positive):
    if len(logits) == 1:
        z = logits[0]
        u = math.exp(-abs(z))
        return z >= 0, (1 / (1 + u) if z >= 0 else u / (1 + u))
    if positive < 0 or positive >= len(logits):
        raise ValueError("positive class index outside output range")
    m = max(logits)
    p = math.exp(logits[positive] - m) / math.fsum(math.exp(z - m) for z in logits)
    return logits.index(m) == positive, p


def compare(a, b, positive):
    if not a or len(a) != len(b):
        raise ValueError("inconsistent prediction counts")
    modes = {len(row) for values in (a, b) for row in values}
    if len(modes) != 1 or 0 in modes:
        raise ValueError("inconsistent output sizes")
    switches = []
    shifts = []
    for left, right in zip(a, b, strict=True):
        if not all(math.isfinite(x) for row in (left, right) for x in row):
            raise ValueError("nonfinite outputs")
        i, x = pair_decision(left, positive)
        j, y = pair_decision(right, positive)
        switches.append(i != j)
        shifts.append(abs(x - y))
    return dict(
        n=len(a),
        changed=sum(switches),
        rate=sum(switches) / len(a),
        mean_absolute_score_difference=math.fsum(shifts) / len(a),
        maximum_absolute_score_difference=max(shifts),
        blocks_with_changes=sum(any(switches[i : i + BLOCK]) for i in range(0, len(a), BLOCK)),
    )


def evaluate(model, rows, pad, positive):
    import numpy as np
    import onnxruntime as ort

    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for name in ("intra_op", "inter_op"):
        cfg.add_session_config_entry("session." + name + ".allow_spinning", "0")
    blob = Path(model).read_bytes()
    signature = hashlib.sha256(blob).hexdigest()
    start = time.process_time()
    session = ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])
    init = time.process_time() - start
    del blob
    dtypes = {"tensor(int64)": np.int64, "tensor(int32)": np.int32}
    types = {x.name: dtypes[x.type] for x in session.get_inputs()}
    if not {"input_ids", "attention_mask"} <= set(types) <= {"input_ids", "attention_mask", "token_type_ids"}:
        raise ValueError("model expects unsupported input fields")
    if len(session.get_outputs()) != 1:
        raise ValueError("expected one output tensor of logits")
    runs = []
    elapsed = {}
    signatures = []
    for mode in ("A", "B", "A_repeat"):
        predictions = [None] * len(rows)
        cpu = 0.0
        for group, feed in signed_stream(rows, mode[0], pad, types, np):
            if group is None:
                signatures.append(feed)
                break
            t = time.process_time()
            y = session.run(None, feed)[0]
            cpu += time.process_time() - t
            if y.ndim != 2 or y.shape[0] != SIZE or y.shape[1] < 1 or not np.issubdtype(y.dtype, np.floating):
                raise ValueError("expected floating point logits [batch, class]")
            for index, result in zip(group, y.astype(float).tolist(), strict=True):
                predictions[index] = result
        elapsed[mode] = cpu
        runs.append(predictions)
    if len({s[1] for s in signatures}) != 1 or signatures[0] != signatures[2]:
        raise ValueError("ordered row inputs or repeat tensors differ")
    if runs[0] != runs[2]:
        raise ValueError("the repeated run had different logits")
    del session
    gc.collect()
    peers = compare(runs[0], runs[1], positive)
    peers["equal_mixture_binary_error_lower_bound"] = peers["rate"] / 2
    public = dict(
        model_sha256=signature,
        onnxruntime=ort.__version__,
        session_cpu_s=init,
        inference_cpu_s=elapsed,
        peers=peers,
    )
    return public, signatures, runs[:2]


def run(args):
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    items = prepare(args.jsonl)
    rows, pad, truncated = encode(items, args.tokenizer, args.pad_id)
    unique = len({(tuple(r[2]), tuple(r[3])) for r in rows})
    result = dict(
        rows=len(rows),
        truncated_rows=truncated,
        repeated_encodings=len(rows) - unique,
        block_size=BLOCK,
        batch_size=SIZE,
    )
    mode, ids, logits = evaluate(args.model, rows, pad, args.positive_class)
    result["model"] = mode
    if args.reference:
        ref, expected, target = evaluate(args.reference, rows, pad, args.positive_class)
        if expected != ids:
            raise ValueError("reference uses different input tensors")
        result["reference"] = ref
        result["model_vs_reference"] = {
            key: compare(x, y, args.positive_class)
            for key, x, y in zip(("A", "B"), logits, target, strict=True)
        }
    result["changed_with_peers"] = mode["peers"]["changed"] > 0
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument(
        "--positive-class", type=int, default=1, help="positive class index for multiple logits"
    )
    parser.add_argument("--pad-id", type=int)
    parser.add_argument("--reference", type=Path, help="optional matching FP32 ONNX model")
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as e:
        msg = str(e) if type(e) is ValueError else type(e).__name__
        print(f"Check failed: {msg}. See --help for inputs.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True))
    return int(result["changed_with_peers"])


if __name__ == "__main__":
    raise SystemExit(main())
