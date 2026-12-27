"""Standard-library recheck of all model scores, decisions, search rankings and label-free flags."""

from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
from cpu_multi import BUNDLE, ORDER, PINS, digest

OUT = Path("multi_results")
MODES = ("s8", "precision", "u8", "fp32")


def table(name):
    if name.endswith(".gz"):
        with gzip.open(OUT / name, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f, delimiter="\t"))
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify(logits):
    if len(logits) == 1:
        z = logits[0]
        t = math.exp(-abs(z))
        return 1 / (1 + t) if z >= 0 else t / (1 + t), int(z >= 0)
    weights = [math.exp(x - max(logits)) for x in logits]
    return weights[1] / sum(weights), int(logits.index(max(logits)) == 1)


def predictions(records, truth, ranking, short=False):
    result = {}
    for mode in MODES:
        r = records[mode]["short"] if short else records[mode]
        groups = defaultdict(list)
        for i, z in zip(r["ids"], r["values"], strict=True):
            group, y = truth[i]
            groups[group].append((i, z, y))
        indexed = {}
        for g, items in groups.items():
            if ranking:
                order = sorted(items, key=lambda q: (-q[1][0], q[0]))
                winner = order[0][0]
                first = next((k for k, q in enumerate(order, 1) if q[2]), 0)
                indexed[g] = (winner, 1 / first if first else 0.0, int(first > 0))
            else:
                assert len(items) == 1
                _, z, y = items[0]
                p, d = classify(z)
                indexed[g] = (d, p, y)
        result[mode] = indexed
    return result


def near(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1.0e-11):
        raise ValueError(f"{x} does not match {y}")


def verify():
    for path in ["multi_plan.sha256", "multi_short_plan.sha256", "multi_code.sha256"]:
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    for name, value in json.loads((OUT / "files.json").read_text()).items():
        assert digest((OUT / name).read_bytes()) == value
    with gzip.open(OUT / "raw.json.gz", "rt", encoding="utf-8") as f:
        raw = json.load(f)
    assert raw["mode"] == "full" and set(raw["models"]) == set(ORDER)
    assert raw["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
    files = json.loads(Path("multi_files.json").read_text())
    truth = defaultdict(dict)
    for r in table("labels.tsv.gz"):
        positive = int(r["label"]) == (0 if r["task"] in ("qnli", "rte") else 1)
        assert positive == bool(int(r["positive"]))
        truth[r["task"]][int(r["idx"])] = (r["group"], int(positive))
    metrics = {
        (r["model"], r["mode"]): r for file in ("ranking.csv", "classification.csv") for r in table(file)
    }
    traces = defaultdict(dict)
    for row in table("classified.tsv.gz"):
        key = row["model"]
        group = truth[files["models"][key]["task"]][int(row["idx"])][0]
        traces[key][group] = row
    for row in table("ranked_questions.tsv.gz"):
        traces[row["model"]][row["question_hash"]] = row
    triggers = table("label_free.csv")
    guard = json.loads((OUT / "decision.json").read_text())
    passes = []
    for key in ORDER:
        model = raw["models"][key]
        if "error" in model:
            print("Worker failure", key)
            continue
        meta = model["metadata"]
        assert meta["worker_sha256"] == BUNDLE["multi_worker.py"][0]
        assert meta["manifest_sha256"] == BUNDLE["multi_files.json"][0]
        assert all(meta["versions"][k] == v for k, v in PINS.items())
        task = files["models"][key]["task"]
        for variant in ["s8", "u8", "fp32"]:
            assert meta["files"][variant]["sha256"] == files["models"][key]["files"][variant][1]
        r = model["results"]
        assert len({r[m]["feed_sha256"] for m in MODES}) == 1
        assert len({r[m]["short"]["feed_sha256"] for m in MODES}) == 1
        assert r["off"]["feed_sha256"] == r["off_precision"]["feed_sha256"]
        ranking = task == "wiki"
        full = predictions(r, truth[task], ranking)
        short = predictions(r, truth[task], ranking, True)
        groups = sorted(full["fp32"])
        assert groups[:32] == sorted(short["fp32"])
        assert set(groups) == set(traces[key])
        for mode in MODES:
            ref = metrics[key, mode]
            x = full[mode]
            assert len(x) == int(ref["n"])
            diff = sum(x[g][0] != full["fp32"][g][0] for g in groups)
            near(diff, ref["changed_vs_fp32"])
            near(diff / len(groups), ref["changed_rate"])
            if ranking:
                valid = [g for g in groups if x[g][2]]
                top = sum(x[g][1] == 1 for g in valid)
                near(top, ref["relevant_top1"])
                near(top / len(valid), ref["top1"])
                near(sum(x[g][1] for g in valid) / len(valid), ref["mrr"])
            else:
                near(sum(x[g][0] == x[g][2] for g in groups), ref["correct"])
                near(sum(abs(x[g][1] - full["fp32"][g][1]) for g in groups) / len(groups), ref["mae_fp32"])
            for g, q in x.items():
                sample = traces[key][g]
                near(q[0], sample[mode + ("_top_idx" if ranking else "_class")])
                near(q[1], sample[mode + ("_rr" if ranking else "_p")])
        for t in (u for u in triggers if u["model"] == key):
            for source, subset, name in (
                (full, groups[:32], "fixed"),
                (short, groups[:32], "rebatched"),
                (full, groups[32:], "other"),
            ):
                x, y = source[t["method"]], source[t["reference"]]
                d = sum(x[g][0] != y[g][0] for g in subset)
                near(d, t[name + "_flips"])
                m = sum(abs(x[g][1] - y[g][1]) for g in subset) / len(subset)
                if not ranking:
                    near(m, t[name + "_mae"])
                flag = (d >= 4 if name != "other" else d / len(subset) >= 0.1) and (ranking or m >= 0.1)
                assert flag == (t[name + "_alert"] == "True")
        if not ranking:
            base = metrics[key, "s8"]
            fixed = metrics[key, "precision"]
            alert = all(float(base[m]) >= 0.1 for m in ("changed_rate", "mae_fp32"))
            reduced = all(float(fixed[m]) <= float(base[m]) / 2 for m in ("changed_rate", "mae_fp32"))
            assert guard[key]["recovered"] == (alert and reduced)
            if alert and reduced:
                passes.append(key)
        print(key, "verified", len(groups), "units")
    assert passes == guard["panel"]["models_meeting_condition"]
    assert guard["panel"]["replicated"] == (
        len(passes) >= 2 and bool(set(passes) & {"mrpc_roberta", "sst_distilbert"})
    )
    print("Panel decision verified", guard["panel"])


if __name__ == "__main__":
    verify()
