"""Audit the two split-channel branches. Inference and labels meet only at report time."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
from batch_common import digest
from error_paths import transitions
from fixed_rules import schedule

OUT = Path("channel_results")
FIXED = Path("fixed_results")
GROUPS = ("53", "59")
MODES = ("one", "control", "eight")
SEED = 261231
BOOT = 5000


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(d):
    return (json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def table(rows, compressed=False):
    f = io.StringIO()
    w = csv.DictWriter(
        f, fieldnames=rows[0].keys(), delimiter="\t" if compressed else ",", lineterminator="\n"
    )
    w.writeheader()
    w.writerows(rows)
    text = f.getvalue().encode()
    return gzip.compress(text, compresslevel=5, mtime=0) if compressed else text


def collect(folder):
    trials = {}
    hashes = {}
    for mode in ("cal", *MODES):
        p = folder / (mode + ".json.gz")
        if not p.exists():
            break
        trials[mode] = read(p)
        hashes[mode] = digest(p.read_bytes())
    assert {"cal", "one"} <= set(trials)
    blob = dict(cal=trials.pop("cal"), trials=trials, checksum=hashes)
    return gzip.compress(save(blob), compresslevel=5, mtime=0)


def inspect(d):
    assert set(d) == {"cal", "trials", "checksum"}
    cal = d["cal"]
    assert set(cal) == {"maxima", "choices", "cpu", "source", "rows", "layout"}
    assert set(cal["maxima"]) == set(GROUPS)
    assert set(cal["choices"]) == set(MODES)
    assert set(cal["rows"]) == {"ids", "lengths", "n_truncated", "tokens_sha256"}
    assert set(cal["layout"]) == {
        "widths",
        "n_batches",
        "feed_sha256",
        "rows_sha256",
        "batch_layout_sha256",
    }
    assert all(
        len(v) == 3072 and all(math.isfinite(x) and x >= 0 for x in v) for v in cal["maxima"].values()
    )
    assert set(d["trials"]) in ({*MODES[:1]}, {*MODES[:2]}, {*MODES})
    assert set(d["checksum"]) == {"cal", *d["trials"]}
    for m, s in d["trials"].items():
        assert set(s) == {
            "mode",
            "host",
            "rows",
            "layout",
            "order",
            "source",
            "selected",
            "scores",
            "run_cpu",
            "conversion_cpu",
            "elapsed",
            "peak_MiB",
            "model_sha256",
            "bytes",
            "create_cpu",
        }
        assert set(s["host"]) == {
            "cpu",
            "flags",
            "machine",
            "python",
            "versions",
            "ort_build",
            "execution",
            "hashes",
        }
        assert set(s["rows"]) == set(cal["rows"]) | {"data_sha256"}
        assert set(s["layout"]) == set(cal["layout"])
        assert len(s["scores"]) == 1024 and all(math.isfinite(x) for x in s["scores"])
        assert s["mode"] == m and s["selected"] == cal["choices"][m]
    return True


def verify(d):
    assert inspect(d)
    f = read(FIXED / "raw.json.gz")
    j = read(Path("activation_results/raw.json.gz"))
    cal = d["cal"]
    assert cal["rows"] == j["rows"] and cal["layout"] == j["layout"]
    assert cal["source"] == j["source_sha256"] == f["profiles"]["u8"]["model_sha256"]
    assert len(set(f["rows"]["ids"]) & set(cal["rows"]["ids"])) == 0
    chosen = cal["choices"]
    channel_rows = []
    for group in GROUPS:
        v = cal["maxima"][group]
        ranked = sorted(range(len(v)), key=lambda i: (-v[i], i))
        control = min((digest(f"control|{group}|{i}".encode()), i) for i in ranked[8:])[1]
        assert chosen["control"][group] == [control]
        assert chosen["one"][group] == ranked[:1] and chosen["eight"][group] == ranked[:8]
        for i, k in enumerate(ranked):
            channel_rows.append(
                dict(group=group, rank=i + 1, channel=k, max_abs=v[k], control=int(k == control))
            )
    for k, s in d["trials"].items():
        assert s["order"] == f["packets"] == schedule()
        assert s["rows"] == f["rows"] and s["layout"] == f["layout"]
        assert s["source"] == cal["source"]
        for key in ("cpu", "machine", "ort_build", "versions", "flags", "execution"):
            assert s["host"][key] == f["host"][key]
        for name, expected in s["host"]["hashes"].items():
            assert Path(name).name == name and digest(Path(name).read_bytes()) == expected
    return f, channel_rows


def contrast(y, a, b, draw):
    import numpy as np

    correct = lambda p: (np.asarray(p) == np.asarray(y)).astype(int)
    delta = correct(a) - correct(b)
    blocks = delta.reshape(16, 64).mean(1)
    values = blocks[draw].mean(1)
    lo, hi = np.percentile(values, [1.25, 98.75])
    return dict(
        delta=float(delta.mean()),
        lo975=float(lo),
        hi975=float(hi),
        min_block=float(blocks.min()),
        max_block=float(blocks.max()),
    )


def report(d, recompute):
    f, peaks = verify(d)
    cal = d["cal"]
    trials = d["trials"]
    with gzip.open(FIXED / "scores.tsv.gz", "rt", encoding="utf-8") as stream:
        scores = list(csv.DictReader(stream, delimiter="\t"))
    assert [int(r["idx"]) for r in scores] == f["rows"]["ids"]
    y = [int(r["positive"]) for r in scores]
    z = {m: [float(r[m]) for r in scores] for m in ("u8", "pair")}
    z.update({m: trials[m]["scores"] for m in MODES if m in trials})
    preds = {m: [int(v >= 0.0) for v in vals] for m, vals in z.items()}
    models = {**f["profiles"], **trials}
    metrics = []
    outputs = []
    for j, r in enumerate(scores):
        outputs.append(
            dict(idx=r["idx"], block=j // 64, positive=y[j], **{m: vals[j] for m, vals in z.items()})
        )
    for m, p in preds.items():
        fp = sum(t == 0 and v == 1 for t, v in zip(y, p))
        fn = sum(t == 1 and v == 0 for t, v in zip(y, p))
        ok = len(y) - fp - fn
        src = models[m]
        metrics.append(
            dict(
                mode=m,
                n=len(y),
                correct=ok,
                accuracy=ok / len(y),
                false_positive=fp,
                false_negative=fn,
                fpr=fp / (len(y) - sum(y)),
                sensitivity=1 - fn / sum(y),
                positive_predictions=sum(p),
                changed_vs_original=sum(u != v for u, v in zip(p, preds["u8"])),
                changed_vs_pair=sum(u != v for u, v in zip(p, preds["pair"])),
                cpu_ms=1000 * src["run_cpu"] / len(y),
                size_bytes=src["bytes"],
                added_bytes=src["bytes"] - models["u8"]["bytes"],
                model_sha256=src["model_sha256"],
            )
        )
    pairs = [(m, r) for m in MODES if m in trials for r in ("u8", "pair")]
    if "control" in trials:
        pairs.append(("one", "control"))
    if "eight" in trials:
        pairs.append(("eight", "one"))
    errors = [dict(mode=m, reference=r, **transitions(y, preds[r], preds[m])) for m, r in pairs]
    if recompute:
        import numpy as np

        draw = np.random.default_rng(SEED).integers(0, 16, (BOOT, 16))
        diffs = [dict(mode=m, reference=r, **contrast(y, preds[m], preds[r], draw)) for m, r in pairs]
    else:
        with (OUT / "differences.csv").open() as stream:
            diffs = list(csv.DictReader(stream))
    assert [(r["mode"], r["reference"]) for r in diffs] == pairs
    results = {}
    for row, change in zip(diffs, errors, strict=True):
        assert float(row["delta"]) == (change["fixed"] - change["new_errors"]) / len(y)
        results[row["mode"], row["reference"]] = row

    def passes(m):
        if m not in trials:
            return None
        row = results[m, "u8"]
        return (
            float(row["delta"]) >= 0.05
            and float(row["lo975"]) > 0
            and trials[m]["bytes"] <= models["u8"]["bytes"] * 1.01
        )

    success = passes("one")
    superior = (
        (success and float(results["one", "control"]["lo975"]) > 0) if "control" in trials else None
    )
    verdict = dict(
        K1=success,
        K1_selection=superior,
        K8=passes("eight"),
        seed=SEED,
        bootstrap=BOOT,
        block=64,
        n=len(y),
        positive=sum(y),
        calibration=64,
        calibration_cpu=cal["cpu"],
        completed=[m for m in MODES if m in trials],
    )
    return {
        "metrics.csv": table(metrics),
        "scores.tsv.gz": table(outputs, True),
        "differences.csv": table(diffs),
        "errors_by_type.csv": table(errors),
        "maxima.csv": table(peaks),
        "decision.json": save(verdict),
        "selection.json": save(dict(choices=cal["choices"], source=cal["source"])),
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="read completed label-blind runs from this folder")
    parser.add_argument("--intervals", action="store_true", help="also recompute intervals with NumPy")
    args = parser.parse_args()
    for path in ("channel_plan.sha256", "channel_code.sha256", "fixed_local.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    for directory in (FIXED, Path("activation_results")):
        for name, sha in json.loads((directory / "files.json").read_text()).items():
            assert sha == digest((directory / name).read_bytes())
    raw = collect(args.capture) if args.capture else (OUT / "raw.json.gz").read_bytes()
    output = report(json.loads(gzip.decompress(raw)), bool(args.capture or args.intervals))
    output["raw.json.gz"] = raw
    output["files.json"] = save({k: digest(v) for k, v in output.items()})
    if args.capture:
        OUT.mkdir(exist_ok=True)
        for k, v in output.items():
            (OUT / k).write_bytes(v)
    for k, v in output.items():
        assert (OUT / k).read_bytes() == v, k
    print(
        "Verified channel choices, matched tensors and trial counts.", json.loads(output["decision.json"])
    )


if __name__ == "__main__":
    main()
