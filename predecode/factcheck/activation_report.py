"""Audit activation-rounding diagnostics and compare group ranks with an independent sample. Standard library only."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import statistics
from batch_common import digest

OUT = Path("activation_results")
G = Path("quant_results")
TARGET = {53, 59}


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def tab(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def check(d):
    assert set(d) == {
        "code_sha256",
        "source_sha256",
        "probe_sha256",
        "host",
        "rows",
        "layout",
        "measurements",
        "checks",
        "elapsed",
        "peak_MiB",
    }
    assert d["code_sha256"] == digest(Path("activation_cpu.py").read_bytes())
    assert set(d["host"]) == {
        "cpu",
        "execution",
        "hashes",
        "flags",
        "machine",
        "ort_build",
        "python",
        "versions",
    }
    assert set(d["rows"]) == {"ids", "lengths", "n_truncated", "tokens_sha256"}
    assert set(d["layout"]) == {
        "feed_sha256",
        "rows_sha256",
        "batch_layout_sha256",
        "widths",
        "n_batches",
    }
    assert len(d["rows"]["ids"]) == len(set(d["rows"]["ids"])) == 64
    assert len(d["rows"]["lengths"]) == 64 and d["rows"]["lengths"] == sorted(d["rows"]["lengths"])
    assert d["layout"]["widths"] == d["rows"]["lengths"][7::8] and d["layout"]["n_batches"] == 8
    values = d["measurements"]
    assert len(values) == 400
    assert len(d["checks"]) == 8 and [r["packet"] for r in d["checks"]] == list(range(8))
    for k in d["checks"]:
        assert set(k) == {"packet", "changed", "max_delta", "inference_cpu", "replay_cpu"}
        assert all(math.isfinite(x) and x >= 0 for x in k.values())
    fields = {
        "index",
        "n",
        "nonzero",
        "packet",
        "range_rel",
        "zero",
        "zero2",
        "x2",
        "xerr2",
        "step",
        "to_zero",
        "measured2",
        "replay2",
        "y2",
        "yerr2",
        "max_error_units",
    }
    for r in values:
        assert set(r) == fields
        assert all(math.isfinite(x) and x >= 0 for x in r.values())
        assert 0 < r["nonzero"] <= r["n"] and r["to_zero"] <= r["nonzero"]
        assert r["step"] > 0 and r["zero"] <= 255 and r["x2"] > 0 and r["y2"] > 0 and r["measured2"] > 0
        assert r["zero2"] <= r["xerr2"] * (1 + 1e-7)
        assert r["n"] > 0
    return True


def ranks(seq):
    out = []
    for x in seq:
        below = sum(v < x for v in seq)
        equal = sum(v == x for v in seq)
        out.append(below + (equal + 1) / 2)
    return out


def top(items, key):
    return [s["index"] for s in sorted(items, key=lambda q: (-q[key], q["index"]))[:2]]


def reduce_rows(rows):
    assert len({r["index"] for r in rows}) == 1

    def sums(k):
        return math.fsum(t[k] for t in rows)

    return dict(
        index=rows[0]["index"],
        relative_output=math.sqrt(sums("yerr2") / sums("y2")),
        relative_input=math.sqrt(sums("xerr2") / sums("x2")),
        killed_rate=sums("to_zero") / sums("nonzero"),
        killed_energy=sums("zero2") / sums("x2"),
        step_mean=sums("step") / len(rows),
        step_min=min(r["step"] for r in rows),
        step_max=max(r["step"] for r in rows),
        replay_error=math.sqrt(sums("replay2") / sums("measured2")),
        max_error_units=max(r["max_error_units"] for r in rows),
        range_error=max(r["range_rel"] for r in rows),
    )


def collect(d):
    assert check(d)
    f = read(Path("batch_results/raw.json.gz"))
    g = read(G / "raw.json.gz")
    with (G / "screen.csv").open() as stream:
        screen = {int(r["index"]): r for r in csv.DictReader(stream)}
    assert d["source_sha256"] == g["cal"]["results"]["u8"]["model_sha256"]
    assert TARGET == set(f["choice"]["selected"])
    ids = set(d["rows"]["ids"])
    for other in (g, f):
        for stage in ("cal", "test"):
            assert ids.isdisjoint(other[stage]["rows"]["ids"])
    with gzip.open("multi_results/labels.tsv.gz", "rt", encoding="utf-8") as stream:
        earlier = [int(r["idx"]) for r in csv.DictReader(stream, delimiter="\t") if r["task"] == "qnli"]
    assert len(earlier) == 1024 and ids.isdisjoint(earlier)
    groups = [q["index"] for q in g["groups"] if q["category"] == "constant"]
    assert len(groups) == 50
    by = {(r["packet"], r["index"]): r for r in d["measurements"]}
    assert len(by) == 8 * 50
    group_results = []
    for i in groups:
        rows = [by[k, i] for k in range(8)]
        b = screen[i]
        group_results.append(
            dict(
                **reduce_rows(rows),
                signature=b["signature"],
                first_product=b["first_product"],
                gap_u8=float(b["gap_u8"])
            )
        )
    ranked = sorted(group_results, key=lambda r: (-r["relative_output"], r["index"]))
    order = sorted(group_results, key=lambda r: (-r["relative_input"], r["index"]))
    entries = [dict(rank=k + 1, input_rank=order.index(r) + 1, **r) for k, r in enumerate(ranked)]
    packets = []
    for k in range(8):
        items = [reduce_rows([by[k, i]]) for i in groups]
        a, b = top(items, "relative_output")
        c, e = top(items, "relative_input")
        packets.append(
            dict(
                **d["checks"][k],
                first_output=a,
                second_output=b,
                first_input=c,
                second_input=e,
                match_output=int({a, b} == TARGET),
                match_input=int({c, e} == TARGET)
            )
        )
    remainder = [r for r in entries if r["index"] not in TARGET]

    def corr(key):
        return statistics.correlation(
            ranks([r[key] for r in remainder]), ranks([r["gap_u8"] for r in remainder])
        )

    results = {k: corr(k) for k in ("relative_output", "relative_input")}
    primary = top(entries, "relative_output")
    control = top(entries, "relative_input")
    stable = all(r["changed"] == 0 and r["max_delta"] <= 0.001 for r in packets)
    replay = max(r["replay_error"] for r in entries)
    max_units = max(r["max_error_units"] for r in entries)
    grid = max(r["range_error"] for r in entries)
    ok = stable and replay < 0.001 and max_units < 0.501 and grid < 0.001
    decision = dict(
        instrument_stable=stable,
        probe_consistent=ok,
        J_top_two=ok and set(primary) == TARGET,
        top_output=primary,
        top_input=control,
        J_remaining=ok and results["relative_output"] >= 0.4,
        spearman_48=results,
        packets_output=sum(r["match_output"] for r in packets),
        packets_input=sum(r["match_input"] for r in packets),
        largest_replay_error=replay,
        max_units=max_units,
        relative_step_error=grid,
        max_logit_delta=max(r["max_delta"] for r in packets),
        changed=sum(r["changed"] for r in packets),
        cpu_inference=sum(r["inference_cpu"] for r in packets),
        cpu_replay=sum(r["replay_cpu"] for r in packets),
        wall=d["elapsed"],
        peak_MiB=d["peak_MiB"],
    )
    return {
        "summary.csv": tab(entries),
        "packets.csv": tab(packets),
        "decision.json": json_bytes(decision),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, help="path to the measurement file from activation_cpu.py"
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    for path in ("activation_code.sha256", "activation_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    for name, value in json.loads((G / "files.json").read_text()).items():
        assert value == digest((G / name).read_bytes())
    capture = args.capture or OUT / "raw.json.gz"
    output = collect(read(capture))
    output["raw.json.gz"] = capture.read_bytes()
    output["files.json"] = json_bytes({k: digest(v) for k, v in output.items()})
    if args.capture:
        OUT.mkdir(exist_ok=True)
        for name, value in output.items():
            (OUT / name).write_bytes(value)
    for name, value in output.items():
        assert (OUT / name).read_bytes() == value, name
    print(
        "Verified 400 measurements, 8 packets and 50 groups.",
        json.loads(output["decision.json"])["top_output"],
    )


if __name__ == "__main__":
    main()
