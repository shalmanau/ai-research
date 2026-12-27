"""Check 32 local text examples on the same ONNX CPU with two precision settings.

No network, reference labels or output text. The model must be a trusted
self-contained ONNX sequence classifier returning logits. S8 or INT8 weights
are the intended target. A comparison to a matching FP32 file is optional.

A JSONL record is {"text": "..."} or {"text": "...", "pair": "..."}.
For ranking use --ranking and {"text": "...", "candidates": ["...", "..."]}.
Run with 32 distinct examples in the same language as the model's training.
Exit 0 = no preset signal, 1 = signal, 2 = invalid or non-repeatable run.
Absence of the signal does not certify correctness or safe deployment.
"""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

N = 32


def prepare(path, ranking):
    items = []
    seen = set()
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            fields = {"text", "candidates"} if ranking else {"text", "pair"}
            if not isinstance(r, dict) or not set(r) <= fields or "text" not in r:
                raise ValueError(f"line {i+1}: unexpected input fields")
            text = r["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"line {i+1}: expected non-empty text")
            if ranking:
                choices = r.get("candidates")
                if not isinstance(choices, list) or len(choices) < 2:
                    raise ValueError(f"line {i+1}: at least two candidates required")
            elif "pair" in r:
                choices = [r["pair"]]
            else:
                choices = []
            if any(not isinstance(s, str) or not s.strip() for s in choices):
                raise ValueError(f"line {i+1}: supply non-empty strings")
            ident = (text,) if ranking else (text, *choices)
            if ident in seen:
                raise ValueError(f"line {i+1}: repeated check unit")
            seen.add(ident)
            for pair in choices or [None]:
                items.append((len(items), i, text if pair is None else (text, pair)))
            if len(seen) > N:
                raise ValueError(f"expected exactly {N} lines, found more")
    if len(seen) != N:
        raise ValueError(f"expected exactly {N} lines, found {len(seen)}")
    return items


def encode(items, tokenizer, pad):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer))
    if pad is None:
        candidates = {tok.token_to_id(t) for t in ("<pad>", "[PAD]")} - {None}
        if len(candidates) != 1:
            raise ValueError("specify the tokenizer's padding token ID using --pad-id")
        pad = candidates.pop()
    if pad < 0 or tok.id_to_token(pad) is None:
        raise ValueError("invalid padding token ID")
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    enc = tok.encode_batch([q[2] for q in items])
    rows = []
    for (row, group, _), e in zip(items, enc, strict=True):
        if not (all(e.attention_mask) and 0 < len(e.ids) == len(e.type_ids) == len(e.attention_mask) <= 256):
            raise ValueError("unexpected padding or token type shape")
        rows.append((row, group, e.ids, e.type_ids))
    rows.sort(key=lambda t: (len(t[2]), t[0]))
    return rows, pad, sum(bool(e.overflowing) for e in enc)


def feed(group, pad, spec, np):
    shape = len(group), max(len(q[2]) for q in group)
    ids = np.full(shape, pad, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.int64)
    segments = np.zeros(shape, dtype=np.int64)
    for i, (_, _, tokens, types) in enumerate(group):
        ids[i, : len(tokens)] = tokens
        mask[i, : len(tokens)] = 1
        segments[i, : len(tokens)] = types
    arrays = {"input_ids": ids, "attention_mask": mask, "token_type_ids": segments}
    return {k: arrays[k].astype(t, copy=False) for k, t in spec.items()}


def evaluate(path, rows, pad, precision):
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
    if precision:
        cfg.add_session_config_entry("session.x64quantprecision", "1")
    blob = path if isinstance(path, bytes) else Path(path).read_bytes()
    signature = hashlib.sha256(blob).hexdigest()
    start = time.process_time()
    session = ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])
    init = time.process_time() - start
    del blob
    types = {"tensor(int64)": np.int64, "tensor(int32)": np.int32}
    spec = {t.name: types[t.type] for t in session.get_inputs()}
    if not {"input_ids", "attention_mask"} <= set(spec) <= {"input_ids", "attention_mask", "token_type_ids"}:
        raise ValueError("expected token IDs, attention mask and optional token type IDs")
    if len(session.get_outputs()) != 1:
        raise ValueError("expected a single output tensor of logits")
    points = []
    signature_x = hashlib.sha256()
    cpu = 0.0
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        x = feed(batch, pad, spec, np)
        for k in sorted(x):
            a = x[k]
            signature_x.update(str((k, a.shape, a.dtype.str)).encode())
            signature_x.update(a.tobytes())
        start = time.process_time()
        out = session.run(None, x)[0]
        cpu += time.process_time() - start
        if not (
            out.ndim == 2
            and out.shape[0] == len(batch)
            and out.shape[1] >= 1
            and np.issubdtype(out.dtype, np.floating)
            and np.isfinite(out).all()
        ):
            raise ValueError("expected finite float logits [batch, class]")
        if i == 0:
            baseline = out.copy()
        points.extend(out.astype(float).tolist())
    again = session.run(None, feed(rows[:8], pad, spec, np))[0]
    if not np.array_equal(baseline, again):
        raise ValueError("the first batch was not repeatable")
    del session
    gc.collect()
    return (
        points,
        signature_x.digest(),
        dict(
            model_sha256=signature,
            session_cpu_s=init,
            inference_cpu_s=cpu,
            onnxruntime=ort.__version__,
            session_precision=int(precision),
        ),
    )


def decisions(index, logits, ranking, positive):
    """The first component determines binary agreement or the top candidate."""
    if len({len(z) for z in logits}) != 1 or not all(math.isfinite(x) for z in logits for x in z):
        raise ValueError("invalid logits")
    scores = defaultdict(list)
    for (i, g), z in zip(index, logits, strict=True):
        if ranking:
            if len(z) != 1:
                raise ValueError("ranking requires one logit per candidate")
            scores[g].append((-z[0], i))
        elif len(z) == 1:
            x = z[0]
            t = math.exp(-abs(x))
            scores[g].append((int(x >= 0), 1 / (1 + t) if x >= 0 else t / (1 + t)))
        else:
            if not 0 <= positive < len(z):
                raise ValueError("positive class index outside output range")
            ws = [math.exp(x - max(z)) for x in z]
            scores[g].append((int(z.index(max(z)) == positive), ws[positive] / sum(ws)))
    if len(scores) != N or (not ranking and any(len(v) != 1 for v in scores.values())):
        raise ValueError("expected exactly 32 units")
    return {g: (min(v)[1], None) if ranking else v[0] for g, v in scores.items()}


def compare(left, right, ranking):
    if left.keys() != right.keys() or len(left) != N:
        raise ValueError("groups differ")
    changed = sum(x[0] != right[g][0] for g, x in left.items())
    mae = None if ranking else math.fsum(abs(x[1] - right[g][1]) for g, x in left.items()) / N
    signal = changed >= 4 and (ranking or mae >= 0.10)
    return dict(units=N, changed=changed, mean_absolute_score_difference=mae, signal=signal)


def run(args):
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    items = prepare(args.jsonl, args.ranking)
    rows, pad, truncated = encode(items, args.tokenizer, args.pad_id)
    runs = [("default", args.model, False), ("precision", args.model, True)]
    if args.reference:
        runs.append(("reference", args.reference, False))
    index = [(r[0], r[1]) for r in rows]
    metrics = {}
    answers = {}
    signatures = set()
    for name, path, option in runs:
        logits, feed_hash, info = evaluate(path, rows, pad, option)
        signatures.add((feed_hash, len(logits[0])))
        answers[name] = decisions(index, logits, args.ranking, args.positive_class)
        metrics[name] = info
    if len(signatures) != 1 or metrics["default"]["model_sha256"] != metrics["precision"]["model_sha256"]:
        raise ValueError("input arrays, output shapes or test weights differ")
    comparisons = {}
    for i, x in enumerate(answers):
        for y in list(answers)[i + 1 :]:
            comparisons[x + "_vs_" + y] = compare(answers[x], answers[y], args.ranking)
    return dict(
        task="ranking" if args.ranking else "classification",
        units=N,
        rows=len(rows),
        repeated_candidates=len(items) - len({item[2] for item in items}) if args.ranking else 0,
        truncated_rows=truncated,
        comparisons=comparisons,
        runs=metrics,
        alert=any(v["signal"] for v in comparisons.values()),
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path, help="trusted local ONNX classifier")
    parser.add_argument("tokenizer", type=Path, help="matching local tokenizer.json")
    parser.add_argument("jsonl", type=Path, help="32 inputs without labels")
    parser.add_argument("--reference", type=Path, help="optional matching FP32 ONNX file")
    parser.add_argument("--ranking", action="store_true", help="compare selected candidates for 32 queries")
    parser.add_argument(
        "--positive-class", type=int, default=1, help="positive index if the model has multiple classes"
    )
    parser.add_argument("--pad-id", type=int)
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        # Keep document contents out of logs even if a parser displays offending input.
        message = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(f"Check failed: {message}. See --help for the expected input.", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return int(result["alert"])


if __name__ == "__main__":
    raise SystemExit(main())
