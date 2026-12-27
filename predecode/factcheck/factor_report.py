"""Reassemble per-row outputs from the shuffled packet schedule in the M experiment."""

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import statistics

from batch_common import checksum, digest, layout
from channel_report import read, save, table
from cpu_factor import BUNDLE, PINS
from error_paths import transitions

OUT = Path("factor_results")
N = 1024
SEED = 261232
BOOT = 5000
SIDS = ("A", "B")
CHOSEN = {"53": [573], "59": [1427]}
HASHES = {
    "u8": "06b08fd2c1eaca66567ce68a9086f40e8784f5bc77de113ac90aa89e24f0ea16",
    "pair": "3372ac14e6ed0f38f0b502c115ce3daad5076e2a0a7b6602a6d107f3cb30e673",
    "narrow_keep": "2644bdfa256755179a28f266994808531cfd7120246738f788440259b4dab253",
    "narrow_drop": "6d4a1d2df102c2abead2f3c4f01e624ecef913f88d116656195b56a7c846ebe6",
    "wide_keep": "d95619e1a25344fe9ee2c048d1178499036d5165d9e779c9c68d49fbf6af44bc",
    "wide_drop": "ca60465be2ff292dc15e9aad06c99d3cf7a2f840acd22af41487b9a08f3d0578",
}
MODES = tuple(HASHES)
NK, ND, WK, WD = MODES[2:]
PAIRS = (
    (NK, WK),
    (NK, ND),
    (ND, WD),
    (WK, WD),
    (NK, "pair"),
    (NK, "u8"),
    ("pair", "u8"),
    (ND, "u8"),
    (WK, "u8"),
    (WD, "u8"),
)


def inspect(d):
    assert set(d) == {"host", "rows", "layouts", "workers", "chosen", "wall_seconds"}
    assert d["chosen"] == CHOSEN
    assert 1 <= len(d["workers"]) <= 3
    assert d["wall_seconds"] > 0
    host = d["host"]
    assert set(host) == {
        "cpu",
        "flags",
        "machine",
        "python",
        "versions",
        "ort_build",
        "execution",
        "hashes",
    }
    assert host["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    for k, target in host["hashes"].items():
        assert Path(k).name == k and digest(Path(k).read_bytes()) == target
    assert all(host["versions"][k] == v for k, v in PINS.items())
    assert host["execution"] == "CPUExecutionProvider, one thread, sequential, ORT_ENABLE_ALL"
    tasks = [(p, i) for i in range(128) for p in SIDS]
    tasks.sort(key=lambda t: digest(f"order|{t[0]}|{t[1]}".encode()))
    rows = d["rows"]
    assert set(rows) == {"data_sha256", "ids", "lengths", "n_truncated", "tokens_sha256"}
    assert len(set(rows["ids"])) == len(rows["ids"]) == len(rows["lengths"]) == N
    assert set(d["layouts"]) == set(SIDS)
    for side in SIDS:
        packs = layout(rows["lengths"], side)
        geom = d["layouts"][side]
        assert set(geom) == {"widths", "n_batches", "feed_sha256", "rows_sha256", "batch_layout_sha256"}
        assert geom["batch_layout_sha256"] == checksum(packs) and geom["n_batches"] == 128
        assert geom["widths"] == [w for _, w in packs]
    for i, w in enumerate(d["workers"]):
        assert set(w) == {"worker", "models", "records", "elapsed", "peak_MiB"} and w["worker"] == i
        assert w["elapsed"] > 0 and w["peak_MiB"] > 0
        assert set(w["models"]) == set(MODES)
        for k, r in w["models"].items():
            assert set(r) == {"bytes", "model_sha256", "create_cpu"}
            assert r["model_sha256"] == HASHES[k] and r["create_cpu"] > 0
            assert r["bytes"] == {"u8": 110780501, "pair": 110778459}.get(k, 110812217)
        assert [(r["grouping"], r["index"]) for r in w["records"]] == tasks[i :: len(d["workers"])]
        for r in w["records"]:
            assert set(r) == {"grouping", "index", "order", "outputs"}
            key = f'{r["grouping"]}|{r["index"]}|'
            assert r["order"] == sorted(MODES, key=lambda k: digest((key + k).encode()))
            assert set(r["outputs"]) == set(MODES)
            for info in r["outputs"].values():
                assert set(info) == {"values", "cpu"} and math.isfinite(info["cpu"]) and info["cpu"] > 0
                assert len(info["values"]) == 8 and all(math.isfinite(x) for x in info["values"])
    return True


def collect(d):
    assert inspect(d)
    for directory in ("quant_results", "channel_results"):
        folder = Path(directory)
        for name, sha in json.loads((folder / "files.json").read_text()).items():
            assert digest((folder / name).read_bytes()) == sha
    g = read(Path("quant_results/raw.json.gz"))
    k = read(Path("channel_results/raw.json.gz"))
    assert g["test"]["rows"] == d["rows"] == k["trials"]["one"]["rows"]
    assert g["test"]["layouts"] == d["layouts"]
    assert k["trials"]["one"]["layout"] == d["layouts"]["A"] and k["cal"]["choices"]["one"] == CHOSEN
    assert k["trials"]["one"]["model_sha256"] == HASHES[NK]
    for method, control in (("u8", "u8"), ("pair", "selected")):
        assert g["test"]["results"][control]["model_sha256"] == HASHES[method]
    with gzip.open("quant_results/labels.tsv.gz", "rt", encoding="utf-8") as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    assert [int(r["idx"]) for r in labels] == d["rows"]["ids"]
    gold = [int(r["positive"]) for r in labels]
    assert all(int(r["label"]) + y == 1 for r, y in zip(labels, gold, strict=True))
    assert len(gold) == 1024 and sum(gold) == 547
    scores = {m: {s: [None] * N for s in SIDS} for m in MODES}
    costs = []
    packets = {s: layout(d["rows"]["lengths"], s) for s in SIDS}
    for w in d["workers"]:
        for r in w["records"]:
            side, i = r["grouping"], r["index"]
            rows, width = packets[side][i]
            elapsed = {m: r["outputs"][m]["cpu"] for m in MODES}
            costs.append(
                dict(
                    worker=w["worker"],
                    grouping=side,
                    index=i,
                    width=width,
                    **{m + "_order": r["order"].index(m) for m in MODES},
                    **elapsed,
                )
            )
            for m, info in r["outputs"].items():
                for j, v in zip(rows, info["values"], strict=True):
                    assert scores[m][side][j] is None
                    scores[m][side][j] = v
    assert all(None not in v for a in scores.values() for v in a.values())
    assert len(costs) == 256
    return scores, gold, costs, g, k


def intervals(deltas):
    import numpy as np

    draw = np.random.default_rng(SEED).integers(0, 16, (BOOT, 16))
    result = []
    for (m, r), delta in deltas.items():
        blocks = np.array(delta, dtype=float).reshape(16, 64).mean(axis=1)
        vals = blocks[draw].mean(axis=1)
        lo, hi = np.percentile(vals, [1.25, 98.75])
        result.append(
            dict(
                mode=m,
                reference=r,
                delta=float(blocks.mean()),
                lo975=float(lo),
                hi975=float(hi),
                min_block=float(blocks.min()),
                max_block=float(blocks.max()),
            )
        )
    return result


def compare(scores, g, k):
    paired = {}
    for m, c in (("u8", "u8"), ("pair", "selected")):
        for i, s in enumerate(SIDS):
            paired["G", m, s] = g["test"]["results"][c]["values"][N * i : N * (i + 1)]
    paired["K", NK, "A"] = k["trials"]["one"]["scores"]
    output = []
    for (study, mode, side), previous in paired.items():
        now = scores[mode][side]
        diff = [abs(x - y) for x, y in zip(previous, now, strict=True)]
        changed = sum((x >= 0) != (y >= 0) for x, y in zip(previous, now, strict=True))
        output.append(
            dict(
                study=study,
                mode=mode,
                grouping=side,
                n=N,
                changed=changed,
                unequal_logits=sum(v > 0 for v in diff),
                logit_mae=math.fsum(diff) / N,
                max_abs_diff=max(diff),
            )
        )
    return output


def calculate(d, recompute):
    scores, gold, costs, g, k = collect(d)
    pred = {m: {s: [int(x >= 0) for x in z] for s, z in side.items()} for m, side in scores.items()}
    detailed = []
    for i, idx in enumerate(d["rows"]["ids"]):
        row = {m + "_" + s: scores[m][s][i] for m in MODES for s in SIDS}
        detailed.append(dict(idx=idx, block=i // 64, positive=gold[i], **row))
    correct = {}
    metrics = []
    for m in MODES:
        pair = pred[m]
        correct[m] = [sum(pair[s][i] == y for s in SIDS) / 2 for i, y in enumerate(gold)]
        stat = {s: transitions(gold, pred["u8"][s], pair[s]) for s in SIDS}
        changes = sum(a != b for a, b in zip(pair["A"], pair["B"], strict=True))
        cpu = math.fsum(r[m] for r in costs)
        baseline = math.fsum(r["u8"] for r in costs)
        metrics.append(
            dict(
                mode=m,
                n=N,
                correct_a=stat["A"]["correct"],
                correct_b=stat["B"]["correct"],
                accuracy=sum(correct[m]) / N,
                false_positive_a=stat["A"]["false_positive"],
                false_positive_b=stat["B"]["false_positive"],
                false_negative_a=stat["A"]["false_negative"],
                false_negative_b=stat["B"]["false_negative"],
                peers_changed=changes,
                peers_rate=changes / N,
                cpu_seconds=cpu,
                cpu_ms=cpu * 1000 / (2 * N),
                relative_to_u8=cpu / baseline,
                median_packet_ratio=statistics.median(r[m] / r["u8"] for r in costs),
                size_bytes=d["workers"][0]["models"][m]["bytes"],
                model_sha256=HASHES[m],
            )
        )
    errors = []
    deltas = {}
    for m, r in PAIRS:
        deltas[m, r] = [a - b for a, b in zip(correct[m], correct[r], strict=True)]
        for s in SIDS:
            errors.append(
                dict(mode=m, reference=r, grouping=s, **transitions(gold, pred[r][s], pred[m][s]))
            )
    if recompute:
        contrasts = intervals(deltas)
    else:
        with (OUT / "differences.csv").open() as stream:
            contrasts = list(csv.DictReader(stream))
    assert tuple((r["mode"], r["reference"]) for r in contrasts) == PAIRS
    outcomes = {}
    for c in contrasts:
        key = c["mode"], c["reference"]
        assert float(c["delta"]) == sum(deltas[key]) / N
        outcomes[key] = float(c["delta"]) >= 0.05 and float(c["lo975"]) > 0
    summary = dict(
        M_scale=outcomes[NK, WK],
        M_contribution=outcomes[NK, ND],
        bootstrap=BOOT,
        seed=SEED,
        block=64,
        n=len(gold),
        positive=sum(gold),
        wall_seconds=d["wall_seconds"],
        workers=len(d["workers"]),
        peak_worker_MiB=max(w["peak_MiB"] for w in d["workers"]),
        packets=len(costs),
        cpu=d["host"]["cpu"],
        same_host_properties_as_G=all(
            d["host"][key] == g["host"][key]
            for key in ("cpu", "flags", "machine", "ort_build", "versions", "execution")
        ),
    )
    return {
        "metrics.csv": table(metrics),
        "differences.csv": table(contrasts),
        "scores.tsv.gz": table(detailed, True),
        "errors_by_type.csv": table(errors),
        "costs.csv": table(costs),
        "decision.json": save(summary),
        "repeated.csv": table(compare(scores, g, k)),
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, help="capture a complete label-blind M result")
    p.add_argument("--intervals", action="store_true", help="also recompute intervals with NumPy")
    args = p.parse_args()
    for path in ("factor_plan.sha256", "factor_code.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    raw = Path(args.capture or OUT / "raw.json.gz").read_bytes()
    output = calculate(json.loads(gzip.decompress(raw)), bool(args.capture or args.intervals))
    output["raw.json.gz"] = raw
    output["files.json"] = save({k: digest(v) for k, v in output.items()})
    if args.capture:
        OUT.mkdir(exist_ok=True)
        for k, v in output.items():
            (OUT / k).write_bytes(v)
    for k, v in output.items():
        assert (OUT / k).read_bytes() == v, k
    print(
        "Verified layout, graph digests, packet order, outcomes and errors.",
        json.loads(output["decision.json"]),
    )


if __name__ == "__main__":
    main()
