"""Prespecified QNLI data selection, packet geometry and label-free projection choice."""

import hashlib
import json
import math
from pathlib import Path

CAL = 64
NTEST = 1024
N_PROJECTIONS = 74
N_BATCH = 8
BLOCK = 64
PINNED = {"onnxruntime": "1.24.4", "onnx": "1.20.1", "flatbuffers": "25.12.19", "tokenizers": "0.22.2"}
FILES = json.loads(Path("multi_files.json").read_text())
MODEL = FILES["models"]["qnli_electra"]
TASK = FILES["tasks"]["qnli"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checksum(obj):
    return digest(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    )


def selected(data):
    assert len(data) == TASK["rows"] == len({r["idx"] for r in data})

    def ordered(root):
        return sorted(data, key=lambda r: digest(f'{root}|qnli|{r["idx"]}'.encode()))

    def normalize(s):
        return " ".join(s.casefold().split())

    first = ordered("multi")[: TASK["limit"]]
    questions = {normalize(r["question"]) for r in first}
    sentences = {normalize(r["sentence"]) for r in first}
    records = []
    for r in ordered("batch"):
        q = normalize(r["question"])
        s = normalize(r["sentence"])
        if q in questions or s in sentences:
            continue
        questions.add(q)
        sentences.add(s)
        records.append(r)
    assert len(records) == 2366 and CAL + NTEST <= len(records)
    return dict(cal=records[:CAL], test=records[CAL : CAL + NTEST])


def layout(lengths, name, cal=False):
    """Return canonical indices in execution order and the actual width per packet."""
    assert name in ("A", "B", "S")
    assert len(lengths) % BLOCK == 0
    assert not cal or name == "A"
    packs = []
    for start in range(0, len(lengths), BLOCK):
        width = max(lengths[start : start + BLOCK])
        for packet in range(N_BATCH):
            ids = [
                start + ((packet - j) % N_BATCH if name == "B" else packet) * N_BATCH + j
                for j in range(N_BATCH)
            ]
            if name == "S":
                packs.extend(([j], width) for j in ids)
            else:
                packs.append((ids, max(lengths[j] for j in ids) if cal else width))
    assert sorted(i for idx, _ in packs for i in idx) == list(range(len(lengths)))
    if name == "B":
        assert all(len({i // N_BATCH for i in idx}) == N_BATCH for idx, _ in packs)
        assert all(j == i % N_BATCH for idx, _ in packs for j, i in enumerate(idx))
    return packs


def probability(logit):
    a = math.exp(-abs(logit))
    return 1 / (1 + a) if logit >= 0 else a / (1 + a)


def mean_difference(x, y):
    return math.fsum(abs(probability(u) - probability(v)) for u, v in zip(x, y, strict=True)) / len(x)


def decide(cal, metadata):
    """No label argument or validation predictions enter this choice."""
    assert set(cal) == {"u8", "fp32", *(str(k) for k in range(N_PROJECTIONS))}
    assert [r["index"] for r in metadata] == list(range(N_PROJECTIONS))
    assert all(len(v["values"]) == CAL for v in cal.values())
    reference = cal["fp32"]["values"]
    residual = {i: mean_difference(cal[str(i)]["values"], reference) for i in range(N_PROJECTIONS)}
    rank = sorted(residual, key=lambda i: (residual[i], i))
    selected_pair = rank[:2]
    control = []
    for idx in selected_pair:
        candidates = [
            i
            for i in range(N_PROJECTIONS)
            if i not in selected_pair + control and metadata[i]["shape"] == metadata[idx]["shape"]
        ]
        if candidates:
            control.append(min(candidates, key=lambda i: digest(f"placebo|{idx}|{i}".encode())))
        else:
            assert metadata[idx]["shape"] == [768, 1]
            control.append(idx)
    norm_order = sorted(residual, key=lambda i: (-metadata[i]["weight_relative_error"], i))
    return dict(
        order=rank,
        selected=selected_pair,
        matched=control,
        weight=norm_order[:2],
        baseline_mae=mean_difference(cal["u8"]["values"], reference),
        projection_mae=[residual[i] for i in range(N_PROJECTIONS)],
    )


def experiments(choice):
    """Names, families, selected projections, activation/weight intervention, packets."""
    top = choice["selected"]
    return [
        ("fp32_A", "fp32", [], "none", "A"),
        ("u8_A", "u8", [], "none", "A"),
        ("both_A", "mixed", top, "both", "A"),
        ("fp32_B", "fp32", [], "none", "B"),
        ("u8_B", "u8", [], "none", "B"),
        ("both_B", "mixed", top, "both", "B"),
        ("first", "mixed", top[:1], "both", "A"),
        ("second", "mixed", top[1:], "both", "A"),
        ("matched", "mixed", choice["matched"], "both", "A"),
        ("weight_selection", "mixed", choice["weight"], "both", "A"),
        ("activation_only", "mixed", top, "activation", "A"),
        ("weight_only", "mixed", top, "weight", "A"),
        ("fp32_S", "fp32", [], "none", "S"),
        ("u8_S", "u8", [], "none", "S"),
        ("all", "mixed", list(range(N_PROJECTIONS)), "both", "A"),
    ]
