"""Report the matched single-option control after both primary hosts are verified."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
from cpu_probe import digest
from cpu_probe_plus import sources, validate
from probe_report import OPT, OFF, OUT, read, verify, matched, logits, quality, pred, shift, write_csv

HOSTS = ("local", "remote")


def attest(original, control):
    v1, v2 = original["metadata"], control["metadata"]
    assert v1["script_sha256"] == digest(sources()[0])
    assert v2["script_sha256"] == digest(sources()[1])
    for key in ["inputs", "versions", "host", "ort_build", "execution", "models", "python"]:
        assert v1[key] == v2[key], key
    for name in original["projection"]:
        assert original["projection"][name]["graph_sha256"] == control["projection"][name]["graph_sha256"]
    x, y = [obj["results"]["s8"] for obj in (original, control)]
    assert x["sha256"] == y["sha256"]
    for opt in (OPT, OFF):
        assert x[opt].keys() == y[opt].keys()
        assert y[opt]["profile"]["executed_providers"] == ["CPUExecutionProvider"]
        for key in x[opt]:
            if key == "profile":
                continue
            assert [r[:2] for r in x[opt][key]] == [r[:2] for r in y[opt][key]]
            assert np.isfinite(np.asarray([r[2:] for r in y[opt][key]], dtype=float)).all()


def collect(original, control):
    ids = list(logits(original["local"], "s8"))
    with (OUT / "per_pair.csv").open() as f:
        labels = {int(r["idx"]): bool(int(r["gold_entailment"])) for r in csv.DictReader(f)}
    assert set(ids) == set(labels)
    gold = np.asarray([labels[k] for k in ids], dtype=bool)
    trace = [dict(idx=k, gold_entailment=int(labels[k])) for k in ids]
    cross, perf, within, project = [], [], [], []
    for mode in ("batched", "single", "wide", "bad_mask", "disabled"):
        x, y = matched(*(logits(control[h], "s8", mode) for h in HOSTS))
        cross.append(dict(condition=mode, **shift(x, y)))
    for h in HOSTS:
        for key, r in control[h]["projection"].items():
            project.append(
                dict(host=h, graph=key, **{k: v for k, v in r.items() if isinstance(v, (int, float))})
            )
        for label in ("s8", "fp32", "u8"):
            for mode in ("batched", "disabled"):
                x, y = matched(logits(original[h], label, mode), logits(control[h], "s8", mode))
                within.append(dict(host=h, reference=label, condition=mode, **shift(x, y)))
        d = logits(control[h], "s8")
        assert list(d) == ids
        z = np.asarray(list(d.values()))
        perf.append(dict(host=h, **quality(z, gold)))
        p, cls = pred(z)
        for i, row in enumerate(trace):
            row[h + "_p"] = p[i, 1]
            row[h + "_entails"] = int(cls[i])
    tests = {
        "precision_between_hosts.csv": cross,
        "precision_within_host.csv": within,
        "precision_human_labels.csv": perf,
        "precision_projection.csv": project,
        "precision_per_pair.csv": trace,
    }
    for file, records in tests.items():
        write_csv(file, records)
    passed = bool(cross[0]["flip_rate"] <= 0.02 and cross[0]["p_mae"] <= 0.01)
    original_failed = json.loads((OUT / "decision.json").read_text())["s8_threshold_reached"]
    decision = {
        "original_alarm": original_failed,
        "stable_with_option": passed,
        "restored": original_failed and passed,
    }
    (OUT / "precision_decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n")
    names = [*tests, "precision_decision.json", "precision_local.json.gz", "precision_remote.json.gz"]
    manifest = {n: digest((OUT / n).read_bytes()) for n in sorted(names)}
    (OUT / "precision_files.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("Transfer", cross[0])
    print("Decisions", decision)
    for r in perf:
        print("Human labels", r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path)
    parser.add_argument("--local", type=Path, default=Path("cache/portability/cpu_probe_precision.json.gz"))
    args = parser.parse_args()
    for line in Path("precision_plan.sha256").read_text().splitlines():
        expected, file = line.split()
        assert digest(Path(file).read_bytes()) == expected
    original = {h: read(OUT / (h + ".json.gz")) for h in HOSTS}
    verify(original["local"], original["remote"])
    control = {}
    locations = {"local": args.local, "remote": args.remote}
    for h in HOSTS:
        dest = OUT / ("precision_" + h + ".json.gz")
        control[h] = validate(locations[h] if args.remote else dest, sources()[1], ("s8",))
        attest(original[h], control[h])
        if args.remote:
            shutil.copyfile(locations[h], dest)
    collect(original, control)


if __name__ == "__main__":
    main()
