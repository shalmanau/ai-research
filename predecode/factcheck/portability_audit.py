"""Standard-library audit of model decision changes and the arithmetic control."""

import csv
import gzip
import json
import math
from pathlib import Path

from check_cpu import verdict
from cpu_probe import digest, PINS, FILES

OUT = Path("portability")
OPT = "ORT_ENABLE_ALL"
OFF = "ORT_DISABLE_ALL"
MODELS = ("s8", "u8", "fp32")
HOSTS = ("local", "remote")


def rows(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def output(line):
    i, signature, *z = line
    assert len(z) == 3 and all(math.isfinite(x) for x in z)
    w = [math.exp(x - max(z)) for x in z]
    return i, (signature, w[1] / sum(w), int(z.index(max(z)) == 1))


def unpack(obj, model, mode="batched"):
    raw = obj["results"][model]
    target = raw[OFF]["batched"] if mode == "disabled" else raw[OPT][mode]
    result = dict(output(r) for r in target)
    assert len(result) == len(target) == (277 if mode == "batched" else 42)
    return result


def compare(x, y, row, identical_inputs=False):
    keys = sorted(set(x) & set(y))
    assert len(keys) == int(row["n"])
    if identical_inputs:
        assert all(x[i][0] == y[i][0] for i in keys)
    flips = sum(x[i][2] != y[i][2] for i in keys)
    mae = sum(abs(x[i][1] - y[i][1]) for i in keys) / len(keys)
    assert flips == int(row["flips"])
    assert math.isclose(flips / len(keys), float(row["flip_rate"]), abs_tol=1e-12)
    assert math.isclose(mae, float(row["p_mae"]), abs_tol=1e-12)
    return flips / len(keys), mae


def check_precision(primary, paired, base_guard):
    from cpu_probe_plus import sources

    for line in Path("precision_plan.sha256").read_text().splitlines():
        expected, file = line.split()
        assert digest(Path(file).read_bytes()) == expected
    for name, hexdigest in json.loads((OUT / "precision_files.json").read_text()).items():
        assert digest((OUT / name).read_bytes()) == hexdigest, name
    controls = {}
    for h in HOSTS:
        with gzip.open(OUT / ("precision_" + h + ".json.gz"), "rt", encoding="utf-8") as f:
            controls[h] = obj = json.load(f)
        assert obj["metadata"]["script_sha256"] == digest(sources()[1])
        for key in ["inputs", "versions", "host", "ort_build", "execution"]:
            assert obj["metadata"][key] == primary[h]["metadata"][key]
        assert obj["results"]["s8"]["sha256"] == FILES["s8"][1]
    between = rows("precision_between_hosts.csv")
    assert len(between) == 5
    for r in between:
        x, y = [unpack(controls[h], "s8", r["condition"]) for h in HOSTS]
        flip, mae = compare(x, y, r, identical_inputs=True)
        if r["condition"] == "batched":
            stable = flip <= 0.02 and mae <= 0.01
    decision = json.loads((OUT / "precision_decision.json").read_text())
    assert decision["original_alarm"] == base_guard["s8_threshold_reached"]
    assert decision["stable_with_option"] == stable
    assert decision["restored"] == (stable and decision["original_alarm"])
    within = rows("precision_within_host.csv")
    assert len(within) == 12
    for r in within:
        h = r["host"]
        x = unpack(primary[h], r["reference"], r["condition"])
        y = unpack(controls[h], "s8", r["condition"])
        compare(x, y, r, identical_inputs=True)
    truth = {int(r["idx"]): int(r["gold_entailment"]) for r in paired}
    flag_trace = rows("precision_per_pair.csv")
    assert {int(r["idx"]): int(r["gold_entailment"]) for r in flag_trace} == truth
    for r in rows("precision_human_labels.csv"):
        h = r["host"]
        data = unpack(controls[h], "s8")
        assert sum(data[i][2] == label for i, label in truth.items()) == int(r["correct"])
        assert sum(data[i][2] and not label for i, label in truth.items()) == int(r["false_support"])
        for t in flag_trace:
            _, p, y = data[int(t["idx"])]
            assert math.isclose(p, float(t[h + "_p"]), abs_tol=1e-12)
            assert y == int(t[h + "_entails"])
    print("Verified precision option, 17 paired comparisons", decision)


def run():
    for line in Path("portability_plan.sha256").read_text().splitlines():
        expected, file = line.split()
        assert digest(Path(file).read_bytes()) == expected, file
    if (OUT / "files.json").exists():
        for name, hexdigest in json.loads((OUT / "files.json").read_text()).items():
            assert digest((OUT / name).read_bytes()) == hexdigest, name
    raw = {}
    for host in HOSTS:
        with gzip.open(OUT / (host + ".json.gz"), "rt", encoding="utf-8") as f:
            raw[host] = d = json.load(f)
        m = d["metadata"]
        assert m["script_sha256"] == digest(Path("cpu_probe.py").read_bytes())
        assert all(m["versions"][k] == v for k, v in PINS.items())
        assert m["inputs"]["n_truncated"] == 0
        assert all(d["results"][k]["sha256"] == FILES[k][1] for k in MODELS)
        print(host, "arithmetic status", verdict(d["projection"]))
    assert raw["local"]["metadata"]["inputs"] == raw["remote"]["metadata"]["inputs"]
    paired = rows("per_pair.csv")
    assert len(paired) == len({x["idx"] for x in paired}) == 277
    guard = {}
    between = rows("between_hosts.csv")
    assert len(between) == 15
    for r in between:
        k, condition = r["model"], r["condition"]
        x, y = [unpack(raw[h], k, condition) for h in HOSTS]
        flip, mae = compare(x, y, r, identical_inputs=True)
        if condition == "batched":
            if k == "s8":
                guard["s8_threshold_reached"] = flip >= 0.10 and mae >= 0.10
            else:
                guard[k + "_stable"] = flip <= 0.02 and mae <= 0.01
    assert guard == json.loads((OUT / "decision.json").read_text())
    for name in ("within_host_fp32.csv", "sensitivity.csv"):
        controls = rows(name)
        assert len(controls) == (6 if name.startswith("within") else 30)
        for r in controls:
            d, k = raw[r["host"]], r["model"]
            if name.startswith("within"):
                compare(unpack(d, "fp32"), unpack(d, k), r, identical_inputs=True)
            else:
                compare(unpack(d, k, r["original"]), unpack(d, k, r["other"]), r)
    quality = rows("human_labels.csv")
    assert len(quality) == 6
    for r in quality:
        h, k = r["host"], r["model"]
        data = unpack(raw[h], k)
        name = h + "_" + k
        correct = false_support = total_no = 0
        for line in paired:
            i = int(line["idx"])
            gold = int(line["gold_entailment"])
            _, p, claim = data[i]
            assert math.isclose(p, float(line[name + "_p"]), abs_tol=1e-12)
            assert claim == int(line[name + "_entails"])
            correct += claim == gold
            total_no += not gold
            false_support += claim and not gold
        assert correct == int(r["correct"])
        assert total_no == int(r["nonentailment"])
        assert false_support == int(r["false_support"])
        assert math.isclose(correct / 277, float(r["accuracy"]))
        assert math.isclose(false_support / total_no, float(r["false_support_rate"]))
    print("Verified 277 pairs, 51 comparisons, 6 quality rows", guard)
    if (OUT / "precision_files.json").exists():
        check_precision(raw, paired, guard)


if __name__ == "__main__":
    run()
