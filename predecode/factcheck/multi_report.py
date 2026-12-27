"""Verify the frozen single-host panel, join public labels locally, and generate tables."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import re
import collections
import shutil
import urllib.request
import numpy as np
from cpu_multi import BUNDLE, ORDER, PINS, digest
from cpu_probe import checksum

OUT = Path("multi_results")
SPEC = json.loads(Path("multi_files.json").read_text())
MODES = ("s8", "precision", "u8", "fp32")
OFF = ("off", "off_precision")
OPT_NAME = "ORT_ENABLE_ALL"
OFF_NAME = "ORT_DISABLE_ALL"
SEED = 1607
BOOT = 2000


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def write(name, rows):
    if not rows:
        return

    def save(f):
        w = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
            lineterminator="\n",
            delimiter="\t" if name.endswith(".tsv.gz") else ",",
        )
        w.writeheader()
        w.writerows(rows)

    if name.endswith(".gz"):
        with gzip.GzipFile(OUT / name, "wb", mtime=0) as g:
            with io.TextIOWrapper(g, encoding="utf-8", newline="") as f:
                save(f)
    else:
        with (OUT / name).open("w", encoding="utf-8", newline="") as f:
            save(f)


def read_tsv(name):
    with gzip.open(OUT / name, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def hkey(task, i):
    return digest(f"multi|{task}|{i}".encode())


def check(run, smoke=False):
    for line in (
        Path("multi_plan.sha256").read_text().splitlines()
        + Path("multi_short_plan.sha256").read_text().splitlines()
    ):
        sha, name = line.split()
        assert digest(Path(name).read_bytes()) == sha
    if Path("multi_code.sha256").exists():
        for line in Path("multi_code.sha256").read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    assert run["mode"] == ("smoke" if smoke else "full")
    assert set(run["models"]) == set(run["selected"])
    if not smoke:
        assert set(run["models"]) == set(ORDER)
    assert run["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    assert digest(Path("multi_files.json").read_bytes()) == BUNDLE["multi_files.json"][0]
    host = None
    for key, m in run["models"].items():
        if "error" in m:
            print("Worker failure", key, m["error"])
            continue
        model = SPEC["models"][key]
        task = SPEC["tasks"][model["task"]]
        meta = m["metadata"]
        assert meta["model"] == key and meta["smoke"] == smoke
        assert meta["worker_sha256"] == BUNDLE["multi_worker.py"][0]
        assert meta["manifest_sha256"] == BUNDLE["multi_files.json"][0]
        assert all(meta["versions"][k] == v for k, v in PINS.items())
        current = (meta["host"], meta["ort_build"], meta["versions"], meta["python"], meta["execution"])
        if host is None:
            host = current
        assert current == host
        for variant in ["s8", "u8", "fp32"]:
            f = meta["files"][variant]
            assert [f["sha256"], f["bytes"]] == model["files"][variant][1:]
        inputs = meta["inputs"]
        assert inputs["n"] == task["limit"] and inputs["pad"] == model["pad"]
        ids = [t[0] for t in inputs["order"]]
        assert len(set(ids)) == len(ids) == task["limit"]
        groups = sorted({t[1] for t in inputs["order"]})
        assert all(re.fullmatch(r"[a-f0-9]{64}", g) for g in groups)
        assert inputs["n_groups"] == len(groups)
        selected = set(groups[:32])
        batches = [ids[i : i + 8] for i in range(0, len(ids), 8)]
        sets = {
            "full": ids,
            "disabled": [k for b in batches[::7] for k in b],
            "short": [i for i, g in inputs["order"] if g in selected],
        }
        if smoke:
            sets["full"] = sets["disabled"] = batches[0] + batches[-1]
            sets["short"] = sets["short"][:8]
        assert set(m["results"]) == set(MODES + OFF)
        records = m["results"]
        for family in ("full", "disabled", "short"):
            tags = OFF if family == "disabled" else MODES
            signatures = set()
            for tag in tags:
                rec = records[tag]
                info = rec["profile"]
                assert info["executed_providers"] == ["CPUExecutionProvider"]
                assert info["level"] == (OFF_NAME if tag in OFF else OPT_NAME)
                assert rec["precision"] == (tag in ("precision", "off_precision"))
                if family == "short":
                    rec = rec["short"]
                assert rec["ids"] == sets[family]
                signatures.add(rec["feed_sha256"])
                if smoke:
                    assert rec["values"] is None
                else:
                    matrix = np.asarray(rec["values"], dtype=float)
                    assert matrix.shape == (len(sets[family]), model["classes"]) and np.isfinite(matrix).all()
            assert len(signatures) == 1
    print("Verified input, metadata and score shapes across", len(run["models"]), "models.")


def capture_labels(run):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    all_rows = []
    for task, spec in SPEC["tasks"].items():
        url, sha, size = spec["file"]
        with urllib.request.urlopen(url, timeout=120) as f:
            raw = f.read()
        assert len(raw) == size and digest(raw) == sha
        data = (
            pq.ParquetFile(pa.BufferReader(raw))
            .read(columns=spec["fields"] + ["label"], use_threads=False)
            .to_pylist()
        )
        assert len(data) == spec["rows"]
        if task == "wiki":
            for i, r in enumerate(data):
                r["idx"] = i
        rows = sorted(data, key=lambda r: hkey(task, r["idx"]))[: spec["limit"]]
        expected = {}
        for r in rows:
            label = int(r.pop("label"))
            assert label in (0, 1)
            positive = int(label == (0 if task in ("qnli", "rte") else 1))
            idx = int(r["idx"])
            group = hkey("wiki", r["question_id"]) if task == "wiki" else hkey(task, idx)
            all_rows.append(dict(task=task, idx=idx, group=group, label=label, positive=positive))
            expected[idx] = group
        signature = checksum(rows)
        for key, m in run["models"].items():
            if "error" in m or SPEC["models"][key]["task"] != task:
                continue
            details = m["metadata"]["inputs"]
            assert signature == details["input_order_sha256"]
            assert dict(details["order"]) == expected
    write("labels.tsv.gz", all_rows)


def sig_cls(z):
    z = np.asarray(z, dtype=float)
    if z.shape[1] == 1:
        return 1 / (1 + np.exp(-np.clip(z[:, 0], -700, 700))), z[:, 0] >= 0
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e[:, 1] / e.sum(axis=1), np.argmax(z, axis=1) == 1


def classify(records, mapping, short=False):
    result = {}
    for mode in MODES:
        r = records[mode]["short"] if short else records[mode]
        p, d = sig_cls(r["values"])
        result[mode] = (p, d)
    groups = [mapping[i][0] for i in r["ids"]]
    y = np.asarray([mapping[i][1] for i in r["ids"]], dtype=bool)
    return groups, y, result


def rank(records, mapping, short=False):
    result = {}
    eligible = {}
    for mode in MODES:
        r = records[mode]["short"] if short else records[mode]
        cases = collections.defaultdict(list)
        for i, v in zip(r["ids"], r["values"], strict=True):
            group, y = mapping[i]
            cases[group].append((-v[0], i, y))
        groups = sorted(cases)
        reciprocal = []
        winner = []
        for g in groups:
            candidates = sorted(cases[g])
            winner.append(candidates[0][1])
            rank = next((k for k, x in enumerate(candidates, 1) if x[2]), 0)
            reciprocal.append(1 / rank if rank else 0.0)
            eligible[g] = rank > 0
        result[mode] = (np.asarray(reciprocal), np.asarray(winner))
    return groups, np.asarray([eligible[g] for g in groups], dtype=bool), result


def diff_ci(d):
    rng = np.random.default_rng(SEED)
    values = np.asarray(d, dtype=float)
    n = len(values)
    sample = values[rng.integers(0, n, (BOOT, n))].mean(1)
    q = np.percentile(sample, [0.625, 2.5, 97.5, 99.375])
    return dict(n=n, delta=values.mean(), lo95=q[1], hi95=q[2], lo9875=q[0], hi9875=q[3])


def warning(flip, delta, ranking, probe):
    crit = flip.sum() >= 4 if probe else flip.mean() >= 0.10
    return bool(crit and (ranking or delta.mean() >= 0.10))


def audit_sample(key, groups, raw, subgroups, short, ranking):
    ordered = np.argsort(np.asarray(groups))
    audit = ordered[:32]
    rest = ordered[32:]
    new = np.argsort(np.asarray(subgroups))
    assert np.array_equal(np.asarray(groups)[audit], np.asarray(subgroups)[new])
    assert len(subgroups) == 32 and len(groups) > 32
    rng = np.random.default_rng(SEED)
    samples = np.vstack([rng.choice(len(groups), 32, replace=False) for _ in range(BOOT)])
    rows = []
    for a, b in (("s8", "fp32"), ("s8", "precision"), ("precision", "fp32"), ("u8", "fp32")):
        flips = raw[a][1] != raw[b][1]
        delta = abs(raw[a][0] - raw[b][0])
        probe = short[a][1][new] != short[b][1][new]
        micro = abs(short[a][0][new] - short[b][0][new])
        alerts = flips[samples].sum(1) >= 4
        if not ranking:
            alerts = alerts & (delta[samples].mean(1) >= 0.10)
        rows.append(
            dict(
                model=key,
                method=a,
                reference=b,
                units=len(groups),
                fixed_n=len(audit),
                fixed_flips=int(flips[audit].sum()),
                fixed_mae=None if ranking else delta[audit].mean(),
                fixed_alert=warning(flips[audit], delta[audit], ranking, True),
                rebatched_flips=int(probe.sum()),
                rebatched_mae=None if ranking else micro.mean(),
                rebatched_alert=warning(probe, micro, ranking, True),
                other_n=len(rest),
                other_flips=int(flips[rest].sum()),
                other_mae=None if ranking else delta[rest].mean(),
                other_alert=warning(flips[rest], delta[rest], ranking, False),
                random_subsets=BOOT,
                random_alert_fraction=alerts.mean(),
            )
        )
    return rows


def collect(run):
    truth = collections.defaultdict(dict)
    for r in read_tsv("labels.tsv.gz"):
        truth[r["task"]][int(r["idx"])] = (r["group"], int(r["positive"]))
    allrows = collections.defaultdict(list)
    verdict = {}
    significant = []
    for key in ORDER:
        d = run["models"][key]
        if "error" in d:
            verdict[key] = {"worker_failed": d["error"]}
            continue
        model = SPEC["models"][key]
        task = model["task"]
        mapping = truth[task]
        r = d["results"]
        meta = d["metadata"]
        info = meta["inputs"]
        assert {k: g for k, (g, _) in mapping.items()} == dict(info["order"])
        is_rank = task == "wiki"
        parse = rank if is_rank else classify
        groups, y, out = parse(r, mapping)
        micro_groups, _, micro = parse(r, mapping, short=True)
        allrows["label_free.csv"].extend(audit_sample(key, groups, out, micro_groups, micro, is_rank))
        ids = r["s8"]["ids"]
        if is_rank:
            for j, g in enumerate(groups):
                row = dict(model=key, question_hash=g, eligible=int(y[j]))
                for mode in MODES:
                    row[mode + "_top_idx"] = out[mode][1][j]
                    row[mode + "_rr"] = out[mode][0][j]
                allrows["ranked_questions.tsv.gz"].append(row)
        else:
            for j, g in enumerate(groups):
                row = dict(model=key, idx=ids[j], gold=int(y[j]))
                for mode in MODES:
                    row[mode + "_p"] = out[mode][0][j]
                    row[mode + "_class"] = int(out[mode][1][j])
                allrows["classified.tsv.gz"].append(row)
        f = {}
        for mode in MODES:
            p, z = out[mode]
            mismatch = z != out["fp32"][1]
            altered = z != out["s8"][1]
            row = dict(
                model=key,
                mode=mode,
                n=len(groups),
                changed_vs_fp32=int(mismatch.sum()),
                changed_rate=mismatch.mean(),
                changed_vs_default=int(altered.sum()),
            )
            if is_rank:
                row.update(
                    eligible=int(y.sum()),
                    relevant_top1=int((p[y] == 1.0).sum()),
                    top1=(p[y] == 1.0).mean(),
                    mrr=p[y].mean(),
                )
                allrows["ranking.csv"].append(row)
            else:
                change = abs(p - out["fp32"][0])
                correct = z == y
                row.update(
                    mae_fp32=change.mean(),
                    p_max_fp32=change.max(),
                    positive_count=int(z.sum()),
                    correct=int(correct.sum()),
                    accuracy=correct.mean(),
                    n_positive=int(y.sum()),
                    false_positive=int((z & ~y).sum()),
                    false_negative=int((~z & y).sum()),
                )
                allrows["classification.csv"].append(row)
            f[mode] = row
        metrics = {}
        if is_rank:
            metrics["top1"] = {m: (out[m][0][y] == 1.0).astype(float) for m in MODES}
            metrics["mrr"] = {m: out[m][0][y] for m in MODES}
        else:
            metrics["accuracy"] = {m: (out[m][1] == y).astype(float) for m in MODES}
        for name, val in metrics.items():
            for a, b in (("precision", "s8"), ("s8", "fp32"), ("precision", "fp32"), ("u8", "fp32")):
                delta = val[a] - val[b]
                ci = diff_ci(delta)
                allrows["quality_differences.csv"].append(
                    dict(
                        model=key,
                        metric=name,
                        method=a,
                        reference=b,
                        gained=int((delta > 0).sum()),
                        lost=int((delta < 0).sum()),
                        **ci,
                    )
                )
                if a == "precision" and b == "s8" and name == "accuracy":
                    primary = ci
        if not is_rank:
            a, b = f["s8"], f["precision"]
            alert = a["changed_rate"] >= 0.10 and a["mae_fp32"] >= 0.10
            halved = b["changed_rate"] <= 0.5 * a["changed_rate"] and b["mae_fp32"] <= 0.5 * a["mae_fp32"]
            if alert and halved:
                significant.append(key)
            verdict[key] = dict(
                substantial=bool(alert),
                halved=bool(halved),
                recovered=bool(alert and halved),
                strict_bounds=bool(b["changed_rate"] <= 0.05 and b["mae_fp32"] <= 0.04),
                accuracy_gain_95=bool(primary["delta"] >= 0.05 and primary["lo95"] > 0),
                accuracy_gain_9875=bool(primary["delta"] >= 0.05 and primary["lo9875"] > 0),
            )
        v, w = [np.asarray(r[m]["values"]) for m in OFF]
        disabled_max = float(abs(v - w).max())
        disabled_flips = None if is_rank else int((sig_cls(v)[1] != sig_cls(w)[1]).sum())
        allrows["controls.csv"].append(
            dict(
                model=key,
                n=info["n"],
                groups=info["n_groups"],
                min_length=info["lengths"][0],
                max_length=info["lengths"][1],
                truncated=info["n_truncated"],
                disabled_rows=len(v),
                disabled_max_logit_change=disabled_max,
                disabled_flips=disabled_flips,
                max_repeat_change=max(t["repeat_delta"] for t in r.values()),
                projection_s8_mismatch=d["projection"]["s8_raw_ORT_ENABLE_ALL"]["exact_mismatch"],
                projection_u8_mismatch=d["projection"]["u8_raw_ORT_ENABLE_ALL"]["exact_mismatch"],
                wall_seconds=meta["elapsed"],
                peak_MiB=meta["max_rss_MiB"],
            )
        )
        for mode in MODES + OFF:
            tag = r[mode]
            short = tag.get("short")
            info = tag["profile"]
            names = info["matrix_input_types"]
            any_signed = any(re.search(r"[(,]int8[,)]", k) for k in names)
            allrows["timing.csv"].append(
                dict(
                    model=key,
                    mode=mode,
                    n=len(tag["values"]),
                    create_cpu=tag["create_cpu"],
                    create_wall=tag["create_wall"],
                    inference_cpu=tag["run_cpu"],
                    inference_wall=tag["run_wall"],
                    cpu_ms_per_row=1000 * tag["run_cpu"] / len(tag["ids"]),
                    probe_n=len(short["ids"]) if short else None,
                    probe_cpu=short["run_cpu"] if short else None,
                    probe_wall=short["run_wall"] if short else None,
                    signed_input_in_profile=any_signed,
                    operator_order=info["operator_order_sha256"],
                )
            )
            for operator, n in sorted(names.items()):
                allrows["operator_types.csv"].append(dict(model=key, mode=mode, signature=operator, count=n))
    verdict["panel"] = {
        "models_meeting_condition": significant,
        "replicated": len(significant) >= 2 and bool(set(significant) & {"mrpc_roberta", "sst_distilbert"}),
    }
    for path, rows in allrows.items():
        write(path, rows)
    (OUT / "decision.json").write_text(json.dumps(verdict, sort_keys=True, indent=2) + "\n")
    files = [*allrows, "raw.json.gz", "labels.tsv.gz", "decision.json"]
    manifest = {name: digest((OUT / name).read_bytes()) for name in sorted(files)}
    (OUT / "files.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print("Panel", verdict["panel"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path)
    parser.add_argument("--smoke", type=Path, help="validate a label-free technical run and exit")
    args = parser.parse_args()
    if args.smoke:
        check(read(args.smoke), smoke=True)
        return
    OUT.mkdir(exist_ok=True)
    if args.remote:
        data = read(args.remote)
        check(data)
        shutil.copyfile(args.remote, OUT / "raw.json.gz")
        capture_labels(data)
    else:
        for name, sha in json.loads((OUT / "files.json").read_text()).items():
            assert digest((OUT / name).read_bytes()) == sha
        data = read(OUT / "raw.json.gz")
        check(data)
    collect(data)


if __name__ == "__main__":
    main()
