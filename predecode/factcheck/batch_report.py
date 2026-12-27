"""Verify the frozen batch controls, join validation labels locally, compute block intervals."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
from batch_common import (
    BLOCK,
    CAL,
    NTEST,
    N_PROJECTIONS,
    MODEL,
    TASK,
    checksum,
    digest,
    decide,
    experiments,
    layout,
    selected,
)
from cpu_batch import BUNDLE, PINS

OUT = Path("batch_results")
BOOT = 5000
SEED = 261228


def read(name):
    with gzip.open(name, "rt", encoding="utf-8") as f:
        return json.load(f)


def write(name, rows):
    text = io.StringIO()
    compressed = name.endswith(".tsv.gz")
    w = csv.DictWriter(
        text, fieldnames=rows[0].keys(), delimiter="\t" if compressed else ",", lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    b = text.getvalue().encode()
    if compressed:
        b = gzip.compress(b, compresslevel=5, mtime=0)
    (OUT / name).write_bytes(b)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")


def check(d):
    for line in (
        Path("batch_code.sha256").read_text().splitlines()
        + Path("batch_plan.sha256").read_text().splitlines()
    ):
        sha, name = line.split()
        assert sha == digest(Path(name).read_bytes())
    host = d["host"]
    assert host["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    assert all(host["versions"][k] == v for k, v in PINS.items())
    assert host["execution"] == "CPUExecutionProvider, one thread, sequential, ORT_ENABLE_ALL"
    assert 1 <= d["workers"] <= 3
    assert len(d["projections"]) == N_PROJECTIONS
    assert not set(d["cal"]["rows"]["ids"]) & set(d["test"]["rows"]["ids"])
    for stage in ("cal", "test"):
        section = d[stage]
        cal = stage == "cal"
        n = CAL if cal else NTEST
        r = section["rows"]
        assert len(set(r["ids"])) == len(r["ids"]) == len(r["lengths"]) == n
        assert list(zip(r["lengths"], r["ids"])) == sorted(zip(r["lengths"], r["ids"]))
        assert max(r["lengths"]) <= 256 and min(r["lengths"]) > 0
        assert len({q["rows_sha256"] for q in section["layouts"].values()}) == 1
        for s in (("A",) if cal else ("A", "B", "S")):
            seq = layout(r["lengths"], s, cal)
            info = section["layouts"][s]
            assert checksum(seq) == info["batch_layout_sha256"]
            assert info["n_batches"] == len(seq) and info["widths"] == [w for _, w in seq]
        if cal:
            jobs = [(str(i), "mixed", [i], "both", "A") for i in range(N_PROJECTIONS)]
            jobs.extend((m, m, [], "none", "A") for m in ("fp32", "u8"))
        else:
            jobs = experiments(d["choice"])
        assert set(section["results"]) == {j[0] for j in jobs}
        for name, family, indices, kind, schedule in jobs:
            x = section["results"][name]
            assert x["intervention"] == kind and x["indices"] == indices and x["schedule"] == schedule
            assert len(x["values"]) == n and all(math.isfinite(z) for z in x["values"])
            assert x["run_cpu"] > 0 and x["create_cpu"] > 0 and x["repeat_max"] <= 1.0e-5
            if family in ("u8", "fp32"):
                assert [x["model_sha256"], x["bytes"]] == MODEL["files"][family][1:]
            else:
                assert x["model_sha256"] != MODEL["files"]["u8"][1]
    assert decide(d["cal"]["results"], d["projections"]) == d["choice"]
    test = d["test"]["results"]
    assert test["both_A"]["model_sha256"] == test["both_B"]["model_sha256"]
    for key in ("first", "second"):
        assert d["cal"]["results"][str(test[key]["indices"][0])]["model_sha256"] == test[key]["model_sha256"]
    print("Verified 74 single replacements, selection, layout invariants and test comparisons.")


def capture(d):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    url, sha, n = TASK["file"]
    with urlopen(url, timeout=100) as stream:
        raw = stream.read()
    assert len(raw) == n and digest(raw) == sha
    source = pq.ParquetFile(pa.BufferReader(raw))
    cols = source.read(columns=TASK["fields"], use_threads=False).to_pylist()
    chosen = selected(cols)
    for stage, data in chosen.items():
        assert checksum(data) == d[stage]["rows"]["data_sha256"]
        assert {r["idx"] for r in data} == set(d[stage]["rows"]["ids"])
    labels = source.read(columns=["idx", "label"], use_threads=False).to_pylist()
    truth = {r["idx"]: r["label"] for r in labels}
    ordered = d["test"]["rows"]["ids"]
    result = [
        dict(idx=i, block=j // BLOCK, label=truth[i], positive=int(truth[i] == 0))
        for j, i in enumerate(ordered)
    ]
    assert all(r["label"] in (0, 1) for r in result)
    write("labels.tsv.gz", result)


def interval(delta, draws):
    d = np.asarray(delta, dtype=float)
    assert d.shape == (NTEST,)
    blocks = d.reshape(-1, BLOCK).mean(1)
    means = blocks[draws].mean(1)
    low, hi, low2, hi2 = np.percentile(means, [2.5, 97.5, 1.25, 98.75])
    return dict(
        delta=float(d.mean()),
        lo95=float(low),
        hi95=float(hi),
        lo975=float(low2),
        hi975=float(hi2),
        min_block=float(blocks.min()),
        max_block=float(blocks.max()),
    )


def collect(d):
    saved = []

    def dump(name, seq):
        write(name, seq)
        saved.append(name)

    choice = d["choice"]
    cal = d["cal"]["results"]
    projections = []
    for rank, i in enumerate(choice["order"], 1):
        m = d["projections"][i]
        x = cal[str(i)]
        projections.append(
            dict(
                rank=rank,
                **m,
                n_parameters=math.prod(m["shape"]),
                restored_mae=choice["projection_mae"][i],
                improvement=choice["baseline_mae"] - choice["projection_mae"][i],
                selected=i in choice["selected"],
                matched=i in choice["matched"],
                weight_control=i in choice["weight"],
                bytes=x["bytes"],
                cpu=x["run_cpu"]
            )
        )
    dump("projection_screen.csv", projections)
    stage = d["test"]
    results = stage["results"]
    names = [j[0] for j in experiments(choice)]
    with gzip.open(OUT / "labels.tsv.gz", "rt", encoding="utf-8") as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    assert [int(r["idx"]) for r in labels] == stage["rows"]["ids"]
    truth = np.array([bool(int(r["positive"])) for r in labels])
    k = NTEST // BLOCK
    draws = np.random.default_rng(SEED).integers(0, k, (BOOT, k))
    z = {m: np.asarray(results[m]["values"]) for m in names}
    p = {m: 1 / (1 + np.exp(-np.clip(t, -700, 700))) for m, t in z.items()}
    y = {m: t >= 0 for m, t in z.items()}
    metrics = {}
    for m in names:
        t = results[m]
        target = "fp32_" + t["schedule"]
        changed = y[m] != y[target]
        shift = abs(p[m] - p[target])
        metrics[m] = dict(
            mode=m,
            n=NTEST,
            reference=target,
            changed_vs_fp32=int(changed.sum()),
            changed_rate=float(changed.mean()),
            mae_fp32=float(shift.mean()),
            correct=int((y[m] == truth).sum()),
            accuracy=float((y[m] == truth).mean()),
            n_positive=int(truth.sum()),
            positive_predictions=int(y[m].sum()),
            false_positive=int((y[m] & ~truth).sum()),
            false_negative=int((~y[m] & truth).sum()),
            intervention=t["intervention"],
            layers="all_74" if len(t["indices"]) == N_PROJECTIONS else " ".join(map(str, t["indices"])),
            size_bytes=t["bytes"],
            session_cpu=t["create_cpu"],
            inference_cpu=t["run_cpu"],
            cpu_ms=1000 * t["run_cpu"] / NTEST,
            wall=t["run_wall"],
            repeat=t["repeat_max"],
        )
    dump("metrics.csv", list(metrics.values()))
    scores = []
    widths = stage["layouts"]["A"]["widths"]
    for j, r in enumerate(labels):
        scores.append(
            dict(**r, length=stage["rows"]["lengths"][j], width=widths[j // 8], **{m: z[m][j] for m in names})
        )
    dump("scores.tsv.gz", scores)
    packet_rows = {}
    packet_counts = {}
    for a, b in (
        ("u8_A", "u8_B"),
        ("fp32_A", "fp32_B"),
        ("both_A", "both_B"),
        ("u8_A", "u8_S"),
        ("fp32_A", "fp32_S"),
    ):
        flips = y[a] != y[b]
        shifts = abs(p[a] - p[b])
        info = interval(flips, draws)
        packet_counts[a, b] = flips.astype(int)
        packet_rows[a, b] = dict(
            method=a,
            reference=b,
            n=NTEST,
            changed=int(flips.sum()),
            rate=info["delta"],
            lo95=info["lo95"],
            hi95=info["hi95"],
            lo975=info["lo975"],
            hi975=info["hi975"],
            mae=float(shifts.mean()),
            max_delta=float(shifts.max()),
            max_logit_delta=float(abs(z[a] - z[b]).max()),
        )
    dump("packets.csv", list(packet_rows.values()))
    packet_diffs = []
    for a, b in (("u8", "fp32"), ("u8", "both"), ("both", "fp32")):
        delta = packet_counts[a + "_A", a + "_B"] - packet_counts[b + "_A", b + "_B"]
        packet_diffs.append(dict(method=a, reference=b, **interval(delta, draws)))
    dump("packet_differences.csv", packet_diffs)
    comps = {}
    pairs = [(m, "u8_A") for m in names if m != "u8_A"]
    pairs.extend((("both_B", "u8_B"), ("both_A", "fp32_A")))
    pairs.extend(
        ("both_A", m)
        for m in (
            "first",
            "second",
            "matched",
            "weight_selection",
            "activation_only",
            "weight_only",
            "all",
            "u8_S",
        )
    )
    for a, b in pairs:
        delta = (y[a] == truth).astype(int) - (y[b] == truth).astype(int)
        comps[a, b] = dict(
            method=a,
            reference=b,
            gained=int((delta == 1).sum()),
            lost=int((delta == -1).sum()),
            **interval(delta, draws)
        )
    dump("quality_differences.csv", list(comps.values()))
    blocks = []
    for j in range(k):
        ids = slice(BLOCK * j, BLOCK * (j + 1))
        blocks.append(
            dict(
                block=j,
                length_min=stage["rows"]["lengths"][BLOCK * j],
                length_max=stage["rows"]["lengths"][BLOCK * (j + 1) - 1],
                width=widths[(BLOCK * j) // 8],
                u8_flips=int(packet_counts["u8_A", "u8_B"][ids].sum()),
                fp32_flips=int(packet_counts["fp32_A", "fp32_B"][ids].sum()),
                pair_flips=int(packet_counts["both_A", "both_B"][ids].sum()),
                **{m + "_correct": int((y[m][ids] == truth[ids]).sum()) for m in names}
            )
        )
    dump("blocks.csv", blocks)
    u = packet_rows["u8_A", "u8_B"]
    f = packet_rows["fp32_A", "fp32_B"]
    effect = u["rate"] >= 0.05 and u["mae"] >= 0.04 and f["rate"] < 0.01 and packet_diffs[0]["lo975"] > 0
    before = metrics["u8_A"]
    after = metrics["both_A"]
    gain = comps["both_A", "u8_A"]
    improved = all(after[k] <= 2 * before[k] / 3 for k in ("mae_fp32", "changed_rate"))
    useful = improved and gain["delta"] >= 0.05 and gain["lo975"] > 0
    preferred = useful and all(comps["both_A", c]["lo975"] > 0 for c in ("matched", "weight_selection"))
    decision = dict(
        F1_peers=bool(effect),
        F2_pair=bool(useful),
        selection_advantage=bool(preferred),
        calibration_rows=CAL,
        test_rows=NTEST,
        selected=choice["selected"],
        shape_control=choice["matched"],
        norm_control=choice["weight"],
        bootstrap=BOOT,
        block_size=BLOCK,
        calibration_cpu=sum(t["create_cpu"] + t["run_cpu"] for t in cal.values()),
    )
    save("decision.json", decision)
    print("Fixed-rule decisions", decision)
    saved.extend(["raw.json.gz", "labels.tsv.gz", "decision.json"])
    save("files.json", {name: digest((OUT / name).read_bytes()) for name in sorted(saved)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.remote:
        data = read(args.remote)
        check(data)
        shutil.copyfile(args.remote, OUT / "raw.json.gz")
        capture(data)
    else:
        for name, sha in json.loads((OUT / "files.json").read_text()).items():
            assert digest((OUT / name).read_bytes()) == sha
        data = read(OUT / "raw.json.gz")
        check(data)
    collect(data)


if __name__ == "__main__":
    main()
