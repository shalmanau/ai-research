"""Recalculate the label-free selection, changes and quality counts without runtime dependencies."""

from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from cpu_batch import digest, BUNDLE, PINS

OUT = Path("batch_results")


def rows(name):
    if name.endswith(".tsv.gz"):
        with gzip.open(OUT / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def near(record, **values):
    for k, v in values.items():
        if not math.isclose(float(record[k]), float(v), abs_tol=1.0e-10, rel_tol=1.0e-10):
            raise ValueError(f"{record.get('mode',record.get('method',''))}, {k}: {record[k]} vs {v}")


def sigmoid(t):
    return 1 / (1 + math.exp(-t)) if t >= 0 else math.exp(t) / (1 + math.exp(t))


def distance(xs, ys):
    return math.fsum(abs(sigmoid(x) - sigmoid(y)) for x, y in zip(xs, ys, strict=True)) / len(xs)


def calibration(data):
    measures = data["cal"]["results"]
    choice = data["choice"]
    projections = data["projections"]
    assert len(measures) == 76 and len(projections) == 74
    target = measures["fp32"]["values"]
    indices = list(range(74))
    loss = {j: distance(measures[str(j)]["values"], target) for j in indices}
    ranking = sorted(indices, key=lambda j: (loss[j], j))
    assert choice["order"] == ranking and choice["selected"] == ranking[:2]
    norms = sorted(indices, key=lambda j: (-projections[j]["weight_relative_error"], j))
    assert choice["weight"] == norms[:2]
    controls = []
    for i in ranking[:2]:
        selected = [
            j for j in ranking[2:] if j not in controls and projections[i]["shape"] == projections[j]["shape"]
        ]
        controls.append(min(selected, key=lambda j: digest(f"placebo|{i}|{j}".encode())) if selected else i)
    assert controls == choice["matched"]
    for i, r in enumerate(rows("projection_screen.csv")):
        j = ranking[i]
        near(
            r,
            rank=i + 1,
            index=j,
            restored_mae=loss[j],
            improvement=distance(measures["u8"]["values"], target) - loss[j],
        )
        assert r["name"] == projections[j]["name"]
    print(
        "Verified 74 interventions, selected",
        ranking[:2],
        "shape control",
        controls,
        "weight control",
        norms[:2],
    )


def geometry(section):
    rows = section["rows"]
    assert len(set(rows["ids"])) == 1024
    assert list(zip(rows["lengths"], rows["ids"])) == sorted(zip(rows["lengths"], rows["ids"]))
    assert len({q["rows_sha256"] for q in section["layouts"].values()}) == 1
    slots = {}
    for name in ("A", "B", "S"):
        packets = []
        position = {}
        for start in range(0, 1024, 64):
            width = max(rows["lengths"][start : start + 64])
            if name == "S":
                packets.extend([[[i], width] for i in range(start, start + 64)])
                continue
            block = [[None] * 8 for _ in range(8)]
            for j in range(64):
                packet, slot = divmod(j, 8)
                k = packet if name == "A" else (packet + slot) % 8
                block[k][slot] = start + j
            for batch in block:
                for slot, i in enumerate(batch):
                    position[i] = (slot, set(batch) - {i})
                packets.append([batch, width])
        signature = digest(json.dumps(packets, separators=(",", ":")).encode())
        assert signature == section["layouts"][name]["batch_layout_sha256"]
        slots[name] = position
    for i in range(1024):
        a, b = slots["A"][i], slots["B"][i]
        assert a[0] == b[0] == i % 8 and len(a[1] | b[1]) == 14
    print("Verified 1024 fixed slots, identical row signatures and seven different neighbors.")


def verify():
    for path in ("batch_code.sha256", "batch_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    for name, sha in json.loads((OUT / "files.json").read_text()).items():
        assert digest((OUT / name).read_bytes()) == sha
    data = json.loads(gzip.decompress((OUT / "raw.json.gz").read_bytes()))
    assert data["host"]["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    assert all(data["host"]["versions"][k] == v for k, v in PINS.items())
    stage = data["test"]
    assert not set(stage["rows"]["ids"]) & set(data["cal"]["rows"]["ids"])
    calibration(data)
    geometry(stage)
    gold = rows("labels.tsv.gz")
    n = 1024
    assert len(gold) == n and [int(r["idx"]) for r in gold] == stage["rows"]["ids"]
    truth = [int(r["label"]) == 0 for r in gold]
    assert truth == [bool(int(r["positive"])) for r in gold]
    z = {k: v["values"] for k, v in stage["results"].items()}
    assert len(z) == 15
    trace = rows("scores.tsv.gz")
    for j, (r, t) in enumerate(zip(trace, gold, strict=True)):
        near(r, idx=t["idx"], block=j // 64, length=stage["rows"]["lengths"][j], positive=int(truth[j]))
        near(r, **{k: v[j] for k, v in z.items()})
    pred = {k: [x >= 0 for x in v] for k, v in z.items()}
    acc = {k: [int(x == y) for x, y in zip(v, truth, strict=True)] for k, v in pred.items()}
    metrics = {}
    for r in rows("metrics.csv"):
        key = r["mode"]
        baseline = "fp32_" + stage["results"][key]["schedule"]
        flips = sum(x != y for x, y in zip(pred[key], pred[baseline], strict=True))
        near(
            r,
            n=n,
            correct=sum(acc[key]),
            accuracy=sum(acc[key]) / n,
            changed_vs_fp32=flips,
            changed_rate=flips / n,
            mae_fp32=distance(z[key], z[baseline]),
            n_positive=sum(truth),
            positive_predictions=sum(pred[key]),
        )
        metrics[key] = r
    packet = {}
    for r in rows("packets.csv"):
        a, b = r["method"], r["reference"]
        count = sum(x != y for x, y in zip(pred[a], pred[b], strict=True))
        near(r, changed=count, rate=count / n, mae=distance(z[a], z[b]))
        packet[a, b] = r
    comparisons = {}
    for r in rows("quality_differences.csv"):
        a, b = r["method"], r["reference"]
        diff = [x - y for x, y in zip(acc[a], acc[b], strict=True)]
        near(r, gained=diff.count(1), lost=diff.count(-1), delta=sum(diff) / n)
        comparisons[a, b] = r
    blocks = rows("blocks.csv")
    assert len(blocks) == 16
    for i, r in enumerate(blocks):
        sl = slice(64 * i, 64 * i + 64)
        near(r, **{m + "_correct": sum(t[sl]) for m, t in acc.items()})
        for name, tag in (("u8", "u8"), ("fp32", "fp32"), ("both", "pair")):
            changes = sum(a != b for a, b in zip(pred[name + "_A"][sl], pred[name + "_B"][sl]))
            near(r, **{tag + "_flips": changes})
    rule = json.loads((OUT / "decision.json").read_text())
    u = packet["u8_A", "u8_B"]
    f = packet["fp32_A", "fp32_B"]
    diff = rows("packet_differences.csv")[0]
    near(diff, delta=float(u["rate"]) - float(f["rate"]))
    assert rule["F1_peers"] == (
        float(u["rate"]) >= 0.05
        and float(u["mae"]) >= 0.04
        and float(f["rate"]) < 0.01
        and float(diff["lo975"]) > 0
    )
    better = all(
        3 * float(metrics["both_A"][m]) <= 2 * float(metrics["u8_A"][m]) for m in ("mae_fp32", "changed_rate")
    )
    gain = comparisons["both_A", "u8_A"]
    assert rule["F2_pair"] == (better and float(gain["delta"]) >= 0.05 and float(gain["lo975"]) > 0)
    assert rule["selection_advantage"] == (
        rule["F2_pair"]
        and all(float(comparisons["both_A", m]["lo975"]) > 0 for m in ("matched", "weight_selection"))
    )
    print(
        "Verified",
        len(metrics),
        "test variants,",
        len(comparisons),
        "quality comparisons. Reported CIs used only for gate checks.",
    )


if __name__ == "__main__":
    verify()
