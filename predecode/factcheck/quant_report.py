"""Validate the U8 activation study, join held-out labels and reproduce paired block intervals."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import shutil
import numpy as np
from cpu_quant import BUNDLE, PINS
from batch_common import MODEL, TASK, digest, checksum, layout
from batch_report import BOOT, interval
from quant_common import CAL, NTEST, GROUPS, BLOCK, encode_rows, experiments, select

OUT = Path("quant_results")
SEED = 261229


def table(name, rows):
    tmp = io.StringIO()
    compressed = name.endswith(".tsv.gz")
    w = csv.DictWriter(tmp, fieldnames=rows[0], delimiter="\t" if compressed else ",", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = tmp.getvalue().encode()
    if compressed:
        b = gzip.compress(b, compresslevel=5, mtime=0)
    (OUT / name).write_bytes(b)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def check(d):
    for file in ("quant_code.sha256", "quant_plan.sha256"):
        for line in Path(file).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    host = d["host"]
    assert host["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    assert all(host["versions"][k] == v for k, v in PINS.items())
    assert host["execution"] == "CPUExecutionProvider, one thread, sequential, ORT_ENABLE_ALL"
    assert 1 <= d["workers"] <= 3
    groups = d["groups"]
    assert len(groups) == GROUPS and sum(len(g["products"]) for g in groups) == 98
    assert len({name for g in groups for name in g["products"]}) == 98
    assert not set(d["cal"]["rows"]["ids"]) & set(d["test"]["rows"]["ids"])
    for stage, n in (("cal", CAL), ("test", NTEST)):
        part = d[stage]
        info = part["rows"]
        assert len(set(info["ids"])) == len(info["ids"]) == len(info["lengths"]) == n
        assert list(zip(info["lengths"], info["ids"])) == sorted(zip(info["lengths"], info["ids"]))
        assert max(info["lengths"]) <= (64 if stage == "cal" else 256) and min(info["lengths"]) >= 1
        assert len({stat["rows_sha256"] for stat in part["layouts"].values()}) == 1
        for s in ("A", "B"):
            packs = layout(info["lengths"], s)
            m = part["layouts"][s]
            assert m["n_batches"] == n // 8 and m["batch_layout_sha256"] == checksum(packs)
            assert m["widths"] == [w for _, w in packs]
        if stage == "cal":
            jobs = [("u8", []), ("fp32", [])] + [(str(i), [i]) for i in range(GROUPS)]
        else:
            jobs = experiments(d["choice"], groups)
        assert set(part["results"]) == {name for name, _ in jobs}
        for name, ids in jobs:
            r = part["results"][name]
            assert r["indices"] == ids and r["create_cpu"] > 0 and r["repeat_max"] <= 1.0e-5
            assert all(t["cpu"] > 0 and t["wall"] > 0 for t in r["timing"].values())
            assert len(r["values"]) == n * 2 and all(math.isfinite(x) for x in r["values"])
            if name in ("u8", "fp32"):
                assert [r["model_sha256"], r["bytes"]] == MODEL["files"][name][1:]
            else:
                assert r["model_sha256"] != MODEL["files"]["u8"][1]
    expected = select(d["cal"]["results"], groups)
    for k in ("selected", "matched", "order", "shift", "oracle"):
        assert expected[k] == d["choice"][k]
    for a, b in zip(expected["sensitivity"], d["choice"]["sensitivity"], strict=True):
        assert all(math.isclose(a[k], b[k], rel_tol=1.0e-12, abs_tol=1.0e-12) for k in a)
    print("Verified 74 single groups and 11 paired test runs with fixed input geometry.")


def capture(d):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from check_batch import signed_stream
    from check_batch_audit import fetch

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    source = pq.ParquetFile(pa.BufferReader(fetch(TASK["file"])))
    data = source.read(columns=TASK["fields"], use_threads=False).to_pylist()
    tokenizer = fetch(MODEL["files"]["tokenizer"])
    types = {k: np.int64 for k in ("input_ids", "attention_mask", "token_type_ids")}
    for stage in ("cal", "test"):
        items, info = encode_rows(data, tokenizer, stage)
        assert info == d[stage]["rows"]
        rows = [(idx, idx, ids, segments) for idx, ids, segments, _, _ in items]
        for mode in ("A", "B"):
            expected = d[stage]["layouts"][mode]
            idx, hashes = next(x for x in signed_stream(rows, mode, 0, types, np) if x[0] is None)
            assert hashes == (expected["feed_sha256"], expected["rows_sha256"])
    print("Reconstructed calibration and test tensors using the local batch check.")
    test_ids = d["test"]["rows"]["ids"]
    lookup = {r["idx"]: i for i, r in enumerate(data)}
    gold = (
        source.read(columns=["idx", "label"], use_threads=False)
        .take([lookup[i] for i in test_ids])
        .to_pylist()
    )
    assert [r["idx"] for r in gold] == test_ids and {r["label"] for r in gold} == {0, 1}
    table(
        "labels.tsv.gz",
        [
            dict(idx=r["idx"], block=i // BLOCK, label=r["label"], positive=int(r["label"] == 0))
            for i, r in enumerate(gold)
        ],
    )


def collect(d):
    files = {}

    def write(name, items):
        table(name, items)
        files[name] = digest((OUT / name).read_bytes())

    cal = d["cal"]["results"]
    choice = d["choice"]
    groups = d["groups"]
    screen = []
    for rank, i in enumerate(choice["order"], 1):
        g = groups[i]
        screen.append(
            dict(
                rank=rank,
                index=i,
                signature=g["signature"],
                products=len(g["products"]),
                first_product=g["products"][0],
                **choice["sensitivity"][i],
                gap_u8=choice["shift_distances"][i],
                gap_fp32=choice["oracle_distances"][i],
                selected=i in choice["selected"],
                matched=i in choice["matched"],
                shift=i in choice["shift"],
                oracle=i in choice["oracle"],
                size_bytes=cal[str(i)]["bytes"]
            )
        )
    write("screen.csv", screen)
    part = d["test"]
    results = part["results"]
    names = [j[0] for j in experiments(choice, groups)]
    with gzip.open(OUT / "labels.tsv.gz", "rt", encoding="utf-8") as f:
        labels = list(csv.DictReader(f, delimiter="\t"))
    assert [int(r["idx"]) for r in labels] == part["rows"]["ids"]
    truth = np.array([bool(int(r["positive"])) for r in labels])
    k = NTEST // BLOCK
    draws = np.random.default_rng(SEED).integers(0, k, (BOOT, k))
    z = {m: np.asarray(results[m]["values"]).reshape(2, NTEST) for m in names}
    p = {m: 1 / (1 + np.exp(-np.clip(t, -700, 700))) for m, t in z.items()}
    y = {m: t >= 0 for m, t in z.items()}
    hits = {m: (t == truth) for m, t in y.items()}
    metrics = {}
    for m in names:
        t = results[m]
        changed = y[m] != y["fp32"]
        peers = y[m][0] != y[m][1]
        confidence = np.maximum(p[m], 1 - p[m]).min(0)
        metrics[m] = dict(
            mode=m,
            n=NTEST,
            correct_a=int(hits[m][0].sum()),
            correct_b=int(hits[m][1].sum()),
            accuracy=float(hits[m].mean()),
            n_positive=int(truth.sum()),
            false_positive_a=int((y[m][0] & ~truth).sum()),
            false_positive_b=int((y[m][1] & ~truth).sum()),
            false_negative_a=int((~y[m][0] & truth).sum()),
            false_negative_b=int((~y[m][1] & truth).sum()),
            changed_vs_fp32_a=int(changed[0].sum()),
            changed_vs_fp32_b=int(changed[1].sum()),
            changed_rate=float(changed.mean()),
            mae_fp32=float(abs(p[m] - p["fp32"]).mean()),
            peers_changed=int(peers.sum()),
            peers_rate=float(peers.mean()),
            peer_confident=int((peers & (confidence >= 0.9)).sum()),
            peers_mae=float(abs(p[m][0] - p[m][1]).mean()),
            groups=len(t["indices"]),
            products=sum(len(groups[i]["products"]) for i in t["indices"]),
            size_bytes=t["bytes"],
            graph_cpu=t["graph_cpu"],
            create_cpu=t["create_cpu"],
            cpu_ms=1000 * sum(r["cpu"] for r in t["timing"].values()) / (2 * NTEST),
            before_MiB=t["before_MiB"],
            warm_MiB=t["warm_MiB"],
            live_MiB=t["live_MiB"],
            repeat_max=t["repeat_max"],
            model_sha256=t["model_sha256"],
        )
    write("metrics.csv", list(metrics.values()))
    scores = []
    widths = part["layouts"]["A"]["widths"]
    for i, r in enumerate(labels):
        scores.append(
            dict(
                **r,
                length=part["rows"]["lengths"][i],
                width=widths[i // 8],
                **{m + "_" + s: z[m][j, i] for m in names for j, s in enumerate(("A", "B"))}
            )
        )
    write("scores.tsv.gz", scores)
    pairs = [(m, "u8") for m in names if m != "u8"]
    pairs.extend(("selected", m) for m in ("matched", "shift", "oracle", "all", "fp32"))
    pairs.extend(("all", m) for m in ("constants", "attention", "fp32"))
    comps = {}
    for a, b in pairs:
        delta = hits[a].astype(int) - hits[b].astype(int)
        comps[a, b] = dict(
            method=a,
            reference=b,
            gained_a=int((delta[0] == 1).sum()),
            lost_a=int((delta[0] == -1).sum()),
            gained_b=int((delta[1] == 1).sum()),
            lost_b=int((delta[1] == -1).sum()),
            **interval(delta.mean(0), draws)
        )
    write("quality_differences.csv", list(comps.values()))
    blocks = []
    for i in range(k):
        j = slice(BLOCK * i, BLOCK * i + BLOCK)
        blocks.append(
            dict(
                block=i,
                width=widths[i * 8],
                **{m + "_correct_of_128": int(hits[m][:, j].sum()) for m in names},
                **{m + "_peers": int((y[m][0, j] != y[m][1, j]).sum()) for m in names}
            )
        )
    write("blocks.csv", blocks)
    u = metrics["u8"]
    r = metrics["selected"]
    a = metrics["all"]

    def improvement(m):
        diff = comps[m, "u8"]
        return diff["delta"] >= 0.05 and diff["lo975"] > 0

    pair = improvement("selected") and all(3 * r[k] <= 2 * u[k] for k in ("changed_rate", "mae_fp32"))
    pair = (
        pair
        and r["peers_rate"] <= u["peers_rate"]
        and r["size_bytes"] <= 1.02 * u["size_bytes"]
        and r["cpu_ms"] <= 1.40 * u["cpu_ms"]
    )
    preferred = pair and all(comps["selected", m]["lo975"] > 0 for m in ("matched", "shift"))
    full = (
        improvement("all")
        and a["changed_rate"] <= 0.05
        and a["mae_fp32"] <= 0.04
        and a["peers_rate"] < 0.01
        and a["size_bytes"] <= 1.02 * u["size_bytes"]
    )
    total = lambda r: r["create_cpu"] + r["graph_cpu"] + sum(x["cpu"] for x in r["timing"].values())
    verdict = dict(
        G1_pair=bool(pair),
        G1_selection_advantage=bool(preferred),
        G2_all=bool(full),
        selected=choice["selected"],
        matched=choice["matched"],
        shift=choice["shift"],
        oracle=choice["oracle"],
        calibration_rows=CAL,
        test_rows=NTEST,
        bootstrap=BOOT,
        block=BLOCK,
        seed=SEED,
        calibration_cpu=sum(total(r) for r in cal.values()),
        screen_cpu_without_fp32=sum(total(r) for m, r in cal.items() if m != "fp32"),
        evaluation_cpu=sum(total(r) for r in results.values()),
        wall_seconds=d["wall_seconds"],
        peak_worker_MiB=max(w["peak_MiB"] for stage in ("cal", "test") for w in d[stage]["workers"]),
    )
    save("decision.json", verdict)
    for name in ("decision.json", "raw.json.gz", "labels.tsv.gz"):
        files[name] = digest((OUT / name).read_bytes())
    save("files.json", files)
    print("Main decisions", verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.remote:
        for name, sha in json.loads((OUT / "files.json").read_text()).items():
            assert digest((OUT / name).read_bytes()) == sha
    source = args.remote or OUT / "raw.json.gz"
    with gzip.open(source, "rt", encoding="utf-8") as f:
        data = json.load(f)
    check(data)
    if args.remote:
        shutil.copyfile(args.remote, OUT / "raw.json.gz")
        capture(data)
    collect(data)


if __name__ == "__main__":
    main()
