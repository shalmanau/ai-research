"""Recalculate the label-free choice and point estimates using only the standard library."""

import csv
import gzip
import json
import math
from pathlib import Path
from batch_audit import near, sigmoid
from batch_common import checksum, digest
from check_batch import packets
from cpu_quant import BUNDLE, PINS

OUT = Path("quant_results")


def rows(name):
    if name.endswith(".tsv.gz"):
        with gzip.open(OUT / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def gap(left, right):
    return math.fsum(abs(a - b) for a, b in zip(left, right, strict=True)) / len(left)


def calibration(d):
    groups = d["groups"]
    cal = d["cal"]["results"]
    choice = d["choice"]
    assert len(cal) == 76 and len(groups) == 74
    assert len({p for g in groups for p in g["products"]}) == 98
    p = {k: [sigmoid(z) for z in v["values"]] for k, v in cal.items()}
    zero = {}
    for i in range(74):
        x = p[str(i)]
        assert len(x) == 256
        l, r = x[:128], x[128:]
        same = gap(l, r)
        # Permuting the second layout by all 127 nonzero circular shifts
        # enumerates every non-matching pair exactly once.
        across = math.fsum(gap(l, r[j:] + r[:j]) for j in range(1, 128)) / 127
        ratio = same / across if across >= 1.0e-8 else 1.0e6
        zero[i] = dict(
            ratio=ratio, across=across, within=same, gap_u8=gap(x, p["u8"]), gap_fp32=gap(x, p["fp32"])
        )
    order = sorted(zero, key=lambda i: (zero[i]["ratio"], i))
    preferred = order[:2]
    control = []
    for j in preferred:
        others = [
            i for i in order[2:] if i not in control and groups[j]["signature"] == groups[i]["signature"]
        ]
        control.append(min(others, key=lambda i: digest(f"matched|{j}|{i}".encode())) if others else j)
    largest = sorted(zero, key=lambda i: (-zero[i]["gap_u8"], i))[:2]
    oracle = sorted(zero, key=lambda i: (zero[i]["gap_fp32"], i))[:2]
    assert preferred == choice["selected"] and control == choice["matched"]
    assert largest == choice["shift"] and oracle == choice["oracle"]
    assert order == choice["order"]
    for rank, row in enumerate(rows("screen.csv"), 1):
        idx = order[rank - 1]
        near(row, rank=rank, index=idx, products=len(groups[idx]["products"]), **zero[idx])
        assert row["signature"] == groups[idx]["signature"]
    print("Verified independent selection over 74 groups. No reference needed for", preferred)


def geometry(d):
    ids = set()
    for stage, n in (("cal", 128), ("test", 1024)):
        t = d[stage]
        info = t["rows"]
        assert len(set(info["ids"])) == n
        assert not ids.intersection(info["ids"])
        ids.update(info["ids"])
        assert len({r["rows_sha256"] for r in t["layouts"].values()}) == 1
        for s in ("A", "B"):
            expected = list(packets(info["lengths"], s))
            assert checksum(expected) == t["layouts"][s]["batch_layout_sha256"]
            assert [w for g, w in expected] == t["layouts"][s]["widths"]
    previous = Path("batch_results/raw.json.gz")
    if previous.is_file():
        f = json.loads(gzip.decompress(previous.read_bytes()))
        for s in ("cal", "test"):
            assert not ids.intersection(f[s]["rows"]["ids"])
    original = Path("multi_results/raw.json.gz")
    if original.is_file():
        m = json.loads(gzip.decompress(original.read_bytes()))
        before = m["models"]["qnli_electra"]["metadata"]["inputs"]["order"]
        assert not ids.intersection(i for i, _ in before)
    print("Verified calibration and test packet layouts, input row signatures and row IDs.")


def report(d):
    labels = rows("labels.tsv.gz")
    trace = rows("scores.tsv.gz")
    data = d["test"]["results"]
    order = d["test"]["rows"]["ids"]
    truth = [int(r["label"]) == 0 for r in labels]
    assert [int(r["idx"]) for r in labels] == order and len(order) == 1024
    n = len(order)
    z = {k: v["values"] for k, v in data.items()}
    assert len(z) == 11 and all(len(v) == 2 * n for v in z.values())
    for i, (r, label) in enumerate(zip(trace, labels, strict=True)):
        near(r, idx=order[i], block=i // 64, positive=int(truth[i]), label=label["label"])
        for j, s in enumerate(("A", "B")):
            near(r, **{k + "_" + s: v[i + j * n] for k, v in z.items()})
    pred = {k: [t >= 0 for t in values] for k, values in z.items()}
    hits = {k: [int(a == b) for a, b in zip(values, 2 * truth, strict=True)] for k, values in pred.items()}
    scores = {k: [sigmoid(t) for t in values] for k, values in z.items()}
    changes = {k: [int(a != b) for a, b in zip(v[:n], v[n:], strict=True)] for k, v in pred.items()}
    metrics = {}
    for r in rows("metrics.csv"):
        key = r["mode"]
        meta = data[key]
        h = hits[key]
        p = scores[key]
        y = pred[key]
        swaps = sum(changes[key])
        delta = [int(a != b) for a, b in zip(y, pred["fp32"], strict=True)]
        near(
            r,
            n=n,
            correct_a=sum(h[:n]),
            correct_b=sum(h[n:]),
            accuracy=sum(h) / (2 * n),
            changed_vs_fp32_a=sum(delta[:n]),
            changed_vs_fp32_b=sum(delta[n:]),
            changed_rate=sum(delta) / (2 * n),
            mae_fp32=gap(p, scores["fp32"]),
            peers_changed=swaps,
            peers_rate=swaps / n,
            peers_mae=gap(p[:n], p[n:]),
            groups=len(meta["indices"]),
            products=sum(len(d["groups"][j]["products"]) for j in meta["indices"]),
            size_bytes=meta["bytes"],
            cpu_ms=1000 * sum(v["cpu"] for v in meta["timing"].values()) / (2 * n),
        )
        for j, s in enumerate(("a", "b")):
            selected = y[n * j : n * (j + 1)]
            near(
                r,
                **{
                    "false_positive_" + s: sum(a and not b for a, b in zip(selected, truth, strict=True)),
                    "false_negative_" + s: sum(not a and b for a, b in zip(selected, truth, strict=True)),
                },
            )
        assert r["model_sha256"] == meta["model_sha256"]
        metrics[key] = r
    assert len(metrics) == 11
    for i, r in enumerate(rows("blocks.csv")):
        part = slice(64 * i, 64 * i + 64)
        near(r, **{k + "_correct_of_128": sum(x[:n][part]) + sum(x[n:][part]) for k, x in hits.items()})
        near(r, **{k + "_peers": sum(x[part]) for k, x in changes.items()})
    comparisons = {}
    for r in rows("quality_differences.csv"):
        a, b = r["method"], r["reference"]
        delta = [u - v for u, v in zip(hits[a], hits[b], strict=True)]
        near(
            r,
            delta=sum(delta) / (2 * n),
            gained_a=delta[:n].count(1),
            lost_a=delta[:n].count(-1),
            gained_b=delta[n:].count(1),
            lost_b=delta[n:].count(-1),
        )
        comparisons[a, b] = r
    report = json.loads((OUT / "decision.json").read_text())

    def ok(name):
        item = comparisons[name, "u8"]
        return float(item["delta"]) >= 0.05 and float(item["lo975"]) > 0

    field = lambda m, k: float(metrics[m][k])
    pair = ok("selected") and all(
        3 * field("selected", v) <= 2 * field("u8", v) for v in ("mae_fp32", "changed_rate")
    )
    pair = pair and all(
        field("selected", k) <= c * field("u8", k)
        for k, c in (("cpu_ms", 1.4), ("size_bytes", 1.02), ("peers_rate", 1.0))
    )
    assert report["G1_pair"] == pair
    assert report["G1_selection_advantage"] == (
        pair and all(float(comparisons["selected", m]["lo975"]) > 0 for m in ("matched", "shift"))
    )
    full = ok("all") and field("all", "changed_rate") <= 0.05 and field("all", "mae_fp32") <= 0.04
    full = (
        full
        and field("all", "peers_rate") < 0.01
        and field("all", "size_bytes") <= 1.02 * field("u8", "size_bytes")
    )
    assert report["G2_all"] == full
    print(
        "Verified 11 scenarios and",
        len(comparisons),
        "quality comparisons. Reported CIs used only for gate checks.",
    )


def main():
    for path in ("quant_code.sha256", "quant_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    for name, value in json.loads((OUT / "files.json").read_text()).items():
        assert value == digest((OUT / name).read_bytes())
    data = json.loads(gzip.decompress((OUT / "raw.json.gz").read_bytes()))
    assert data["host"]["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    assert all(data["host"]["versions"][k] == v for k, v in PINS.items())
    geometry(data)
    calibration(data)
    report(data)


if __name__ == "__main__":
    main()
