"""Frozen row selection and reference-free screening for ELECTRA U8 activation replacements."""

import math
from batch_common import TASK, checksum, digest, probability, selected

CAL = 128
NTEST = 1024
GROUPS = 74
BLOCK = 64
POOL = 254


def reserve(data):
    """Continue the same deduplicated order after all rows of E and F."""
    previous = selected(data)
    used = previous["cal"] + previous["test"]
    first = sorted(data, key=lambda d: digest(f'multi|qnli|{d["idx"]}'.encode()))[: TASK["limit"]]
    fields = ("question", "sentence")

    def norm(s):
        return " ".join(s.casefold().split())

    seen = [{norm(r[k]) for r in first} for k in fields]
    novel = []
    for row in sorted(data, key=lambda d: digest(f'batch|qnli|{d["idx"]}'.encode())):
        values = [norm(row[k]) for k in fields]
        if any(v in h for h, v in zip(seen, values, strict=True)):
            continue
        for h, v in zip(seen, values, strict=True):
            h.add(v)
        novel.append(row)
    assert novel[: len(used)] == used and len(novel) == 2366
    remaining = novel[len(used) :]
    assert len(remaining) == POOL + NTEST
    return {"cal": remaining[:POOL], "test": remaining[POOL:]}


def encode_rows(data, tokenizer_json, stage):
    from tokenizers import Tokenizer

    records = reserve(data)[stage]
    tokenizer = Tokenizer.from_str(tokenizer_json.decode())
    assert tokenizer.token_to_id("[PAD]") == 0
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=256)
    pairs = [(r["question"], r["sentence"]) for r in records]
    items = []
    selected_rows = []
    for row, pair, e in zip(records, pairs, tokenizer.encode_batch(pairs), strict=True):
        check = tokenizer.encode(*pair)
        assert e.ids == check.ids and e.type_ids == check.type_ids and e.offsets == check.offsets
        assert all(e.attention_mask) and 0 < len(e.ids) == len(e.type_ids) <= 256
        if stage == "cal" and (len(e.ids) > 64 or len(items) >= CAL):
            continue
        items.append((row["idx"], e.ids, e.type_ids, checksum(e.offsets), int(bool(e.overflowing))))
        selected_rows.append(row)
    assert len(items) == (CAL if stage == "cal" else NTEST)
    items.sort(key=lambda t: (len(t[1]), t[0]))
    info = dict(
        ids=[t[0] for t in items],
        lengths=[len(t[1]) for t in items],
        n_truncated=sum(t[4] for t in items),
        data_sha256=checksum(selected_rows),
        tokens_sha256=checksum(items),
    )
    return items, info


def estimates(trial):
    z = trial["values"]
    assert len(z) == 2 * CAL
    return [probability(t) for t in z]


def gap(a, b):
    assert len(a) == len(b)
    return math.fsum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def sensitive(values):
    assert len(values) == 2 * CAL
    left, right = values[:CAL], values[CAL:]
    within = gap(left, right)
    across = math.fsum(abs(x - y) for i, x in enumerate(left) for j, y in enumerate(right) if i != j) / (
        CAL * (CAL - 1)
    )
    ratio = within / across if across >= 1.0e-8 else 1.0e6
    return dict(within=within, across=across, ratio=ratio)


def select_without_reference(singles, groups):
    """Accept only the 74 single-group outputs and structural metadata."""
    assert set(singles) == {str(i) for i in range(GROUPS)}
    assert [g["index"] for g in groups] == list(range(GROUPS))
    stats = [sensitive(estimates(singles[str(i)])) for i in range(GROUPS)]
    order = sorted(range(GROUPS), key=lambda i: (stats[i]["ratio"], i))
    selected_pair = order[:2]
    control = []
    for idx in selected_pair:
        others = [
            i
            for i in range(GROUPS)
            if i not in selected_pair + control and groups[i]["signature"] == groups[idx]["signature"]
        ]
        if others:
            control.append(min(others, key=lambda i: digest(f"matched|{idx}|{i}".encode())))
        else:
            assert groups[idx]["signature"] == "constant:768x1"
            control.append(idx)
    return dict(selected=selected_pair, matched=control, order=order, sensitivity=stats)


def select(cal, groups):
    assert set(cal) == {"u8", "fp32", *(str(i) for i in range(GROUPS))}
    singles = {str(i): cal[str(i)] for i in range(GROUPS)}
    result = select_without_reference(singles, groups)
    for key, reverse, name in (("u8", True, "shift"), ("fp32", False, "oracle")):
        ref = estimates(cal[key])
        errors = [gap(estimates(singles[str(i)]), ref) for i in range(GROUPS)]
        result[name] = sorted(range(GROUPS), key=lambda i: (-errors[i] if reverse else errors[i], i))[:2]
        result[name + "_distances"] = errors
    result["baseline"] = sensitive(estimates(cal["u8"]))
    return result


def experiments(choice, groups):
    constant = [g["index"] for g in groups if g["category"] == "constant"]
    qk = [g["index"] for g in groups if g["category"] == "qk"]
    av = [g["index"] for g in groups if g["category"] == "av"]
    assert (len(constant), len(qk), len(av)) == (50, 12, 12)
    return [
        ("u8", []),
        ("fp32", []),
        ("selected", choice["selected"]),
        ("matched", choice["matched"]),
        ("shift", choice["shift"]),
        ("oracle", choice["oracle"]),
        ("constants", constant),
        ("attention", sorted(qk + av)),
        ("all", list(range(GROUPS))),
        ("qk", qk),
        ("av", av),
    ]
