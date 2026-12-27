"""Blind WikiQA runs. One CPU thread, only public model weights, IDs and scores saved."""

from wiki_common import (
    check_files,
    checksum,
    digest,
    fetch,
    groups,
    read_inputs,
    VALIDATION,
    CANDIDATE_COUNT,
    QUESTION_COUNT,
    MODELS,
    MODES,
    FILES,
)
from batch_engine import machine
from restore_u8 import Conversion

import gc
import gzip
import json
from pathlib import Path
import resource
import time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEST = Path("cache/wiki")


def inputs(name, rows, questions):
    spec = MODELS[name]
    tok = Tokenizer.from_str(fetch(spec["files"]["tokenizer"]).decode())
    assert tok.token_to_id("[PAD]") == spec["pad"] == 0
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    texts = [(r["question"], r["answer"]) for r in rows]
    enc = tok.encode_batch(texts)
    for r, e in zip(texts, enc, strict=True):
        one = tok.encode(*r)
        assert e.ids == one.ids and e.type_ids == one.type_ids
        assert e.offsets == one.offsets and e.sequence_ids == one.sequence_ids
        assert all(e.attention_mask) and 0 < len(e.ids) <= 256
    ntrunc = sum(bool(e.overflowing) for e in enc)
    shaft = checksum([[e.offsets, e.sequence_ids] for e in enc])
    packets = []
    signatures = []
    for group in questions:
        assert len({rows[i]["question"] for i in group}) == 1
        ranked = sorted(group, key=lambda i: (len(enc[i].ids), i))
        for start in range(0, len(group), 8):
            ids = ranked[start : start + 8]
            arr = np.zeros((3, len(ids), max(len(enc[i].ids) for i in ids)), np.int64)
            for k, idx in enumerate(ids):
                e = enc[idx]
                d = len(e.ids)
                arr[0, k, :d] = e.ids
                arr[1, k, :d] = 1
                arr[2, k, :d] = e.type_ids
                assert not arr[:, k, d:].any() and arr[1, k].sum() == d
            signatures.append((ids, arr.shape, digest(arr.tobytes())))
            packets.append(
                (ids, dict(zip(("input_ids", "attention_mask", "token_type_ids"), arr, strict=True)))
            )
    assert sorted(i for ids, _ in packets for i in ids) == list(range(CANDIDATE_COUNT))
    assert len(packets) == 471
    return packets, dict(
        offsets_sha256=shaft,
        packets_sha256=checksum(signatures),
        truncated=ntrunc,
        n_batches=len(packets),
    )


def probe(blob, packets, kind):
    if hasattr(ort, "disable_telemetry_events"):
        ort.disable_telemetry_events()
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for target in ("inter_op", "intra_op"):
        cfg.add_session_config_entry("session." + target + ".allow_spinning", "0")
    start = time.monotonic()
    t0 = time.process_time()
    model = ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])
    load = time.process_time() - t0
    types = {"tensor(int32)": np.int32, "tensor(int64)": np.int64}
    names = {q.name: types[q.type] for q in model.get_inputs()}
    assert (
        {"input_ids", "attention_mask"} <= set(names) <= {"input_ids", "attention_mask", "token_type_ids"}
    )
    assert len(model.get_outputs()) == 1
    if kind != "minilm":
        assert len(names) == 3 and set(names.values()) == {np.int64}

    def predict(k):
        ids, arrays = packets[k]
        values = {name: arrays[name].astype(dtype, copy=False) for name, dtype in names.items()}
        t = time.process_time()
        out = model.run(None, values)[0]
        cost = time.process_time() - t
        assert out.shape == (len(ids), 1) and np.isfinite(out).all()
        return out[:, 0].astype(float).tolist(), cost

    warm = predict(0)[0]
    logits = [None] * CANDIDATE_COUNT
    cpu = 0.0
    for k, (ids, _) in enumerate(packets):
        out, c = predict(k)
        cpu += c
        if k == 0:
            assert warm == out
        for i, v in zip(ids, out, strict=True):
            assert logits[i] is None
            logits[i] = v
        if k % 50 == 49:
            print(
                kind,
                k + 1,
                "/",
                len(packets),
                "batches",
                round(time.monotonic() - start, 1),
                "s",
                round(cpu, 1),
                "CPU s",
                flush=True,
            )
    assert warm == predict(0)[0] and None not in logits
    return dict(
        mode=kind,
        model_sha256=digest(blob),
        bytes=len(blob),
        logits=logits,
        create_cpu=load,
        run_cpu=cpu,
        wall=time.monotonic() - start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        repeat_delta=0.0,
    )


def overlap(rows):
    def norm(x):
        return " ".join(x.casefold().split())

    q = {norm(r["question"]) for r in rows}
    answers = {norm(r["answer"]) for r in rows}
    out = dict(unique_questions=len(q), unique_answers=len(answers))
    for task, col in (("wiki", "answer"), ("qnli", "sentence")):
        ref = read_inputs(FILES["tasks"][task]["file"], ["question", col])
        out[task] = dict(
            questions=len(q & {norm(r["question"]) for r in ref}),
            answers=len(answers & {norm(r[col]) for r in ref}),
        )
    return out


def run():
    assert __debug__
    check_files("wiki_code.sha256", "wiki_plan.sha256", "fixed_code.sha256", "quant_code.sha256")
    DEST.mkdir(parents=True, exist_ok=True)
    host = machine()
    host["wiki_sha256"] = digest(Path("wiki_cpu.py").read_bytes())
    rows = read_inputs(VALIDATION, ["question_id", "question", "answer"])
    questions = groups(rows)
    assert len(questions) == QUESTION_COUNT
    common = dict(
        validation_sha256=VALIDATION[1],
        input_sha256=checksum(rows),
        groups=questions,
        overlap=overlap(rows),
        host=host,
    )
    packets = {}
    factory = None
    t = time.monotonic()
    for kind in MODES:
        name = "minilm" if kind == "minilm" else "electra"
        spec = MODELS[name]
        if name not in packets:
            packets[name] = inputs(name, rows, questions)
        if name == "minilm":
            blob = fetch(spec["files"]["fp32"])
        else:
            if factory is None:
                factory = Conversion(fetch(spec["files"]["u8"]))
                assert len(factory.groups) == 74
                assert [factory.groups[i]["products"] for i in (53, 59)] == [
                    [f"/electra/encoder/layer.{i}/output/dense/MatMul_quant"] for i in (8, 9)
                ]
            if kind == "u8":
                blob = factory.blob
            else:
                blob = factory.variant([53, 59] if kind == "pair" else list(range(74)), validate=True)
        print("starting", kind, round(time.monotonic() - t, 1), "s", flush=True)
        profile = probe(blob, packets[name][0], kind)
        del blob
        gc.collect()
        info = dict(common=common, inputs=packets[name][1], profile=profile)
        raw = json.dumps(info, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        target = DEST / (kind + ".json.gz")
        target.write_bytes(gzip.compress(raw, compresslevel=5, mtime=0))
        print(
            kind, "complete", digest(target.read_bytes()), round(time.monotonic() - t, 1), "s", flush=True
        )


if __name__ == "__main__":
    run()
