"""Recompute the WikiQA transfer policy. Only --capture downloads public validation labels."""

import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import numpy as np
from wiki_common import (
    check_files,
    checksum,
    digest,
    groups,
    ranking,
    read_inputs,
    VALIDATION,
    OUTPUT,
    MODELS,
    MODES,
    BUDGETS,
    SEED,
    BOOTSTRAP,
    QUESTION_COUNT as N,
    CANDIDATE_COUNT as M,
)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def save(name, obj):
    text = json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n"
    if name.endswith(".gz"):
        (OUTPUT / name).write_bytes(gzip.compress(text.encode(), compresslevel=5, mtime=0))
    else:
        (OUTPUT / name).write_text(text)


def save_rows(name, rows):
    temp = io.StringIO()
    compressed = name.endswith(".tsv.gz")
    writer = csv.DictWriter(
        temp, list(rows[0]), delimiter="\t" if compressed else ",", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    text = temp.getvalue()
    if compressed:
        (OUTPUT / name).write_bytes(gzip.compress(text.encode(), compresslevel=5, mtime=0))
    else:
        (OUTPUT / name).write_text(text)


def validate(data):
    common = data["common"]
    assert common["validation_sha256"] == VALIDATION[1]
    assert len(common["groups"]) == N
    assert sorted(i for g in common["groups"] for i in g) == list(range(M))
    assert common["host"]["wiki_sha256"] == digest(Path("wiki_cpu.py").read_bytes())
    for name, value in common["host"]["hashes"].items():
        assert name in ("batch_engine.py", "batch_common.py", "multi_files.json")
        assert value == digest(Path(name).read_bytes())
    modes = data["modes"]
    assert tuple(modes) in (MODES, MODES[:3], MODES[:2])
    checks = read(Path("fixed_results/raw.json.gz"))["profiles"]
    expected = {k: v["model_sha256"] for k, v in checks.items()}
    expected["minilm"] = MODELS["minilm"]["files"]["fp32"][1]
    expected["all"] = "3f69dba2aefc7d23d7aed7e344d2780e76a9ee2d183b685a6b86b455613ff5c0"
    for m in modes:
        trial = data["trials"][m]
        p = trial["profile"]
        assert p["mode"] == m and p["model_sha256"] == expected[m], (m, p["model_sha256"])
        assert len(p["logits"]) == M and all(math.isfinite(z) for z in p["logits"])
        assert p["repeat_delta"] == 0 and trial["inputs"]["n_batches"] == 471
        if m != "minilm":
            assert trial["inputs"] == data["trials"]["u8"]["inputs"]


def capture(folder):
    profiles = {}
    for m in MODES:
        path = folder / (m + ".json.gz")
        if not path.exists():
            break
        trial = read(path)
        if not profiles:
            common = trial["common"]
        assert trial.pop("common") == common
        trial["source_sha256"] = digest(path.read_bytes())
        profiles[m] = trial
    data = dict(common=common, trials=profiles, modes=list(profiles))
    validate(data)
    # Check that all row IDs and texts match, before joining the answer labels.
    fields = ["question_id", "question", "answer"]
    rows = read_inputs(VALIDATION, fields)
    assert checksum(rows) == common["input_sha256"] and groups(rows) == common["groups"]
    save("raw.json.gz", data)
    lab = read_inputs(VALIDATION, ["question_id", "label"])
    assert groups(lab) == common["groups"] and len(lab) == M
    labels = [r["label"] for r in lab]
    assert set(labels) == {0, 1}
    save_rows("labels.tsv.gz", [dict(idx=i, answer=y) for i, y in enumerate(labels)])


def summarize(mode, trial, grouped, y, sample):
    p = trial["profile"]
    z = p["logits"]
    order, priority = ranking(grouped, z)
    answerable = {j for j, g in enumerate(grouped) if any(y[i] for i in g)}
    invalid = set(range(N)) - answerable
    npos = len(answerable)
    reverse = {j: i + 1 for i, j in enumerate(priority)}
    per_query = []
    for j, candidates in enumerate(order):
        rank = next((k + 1 for k, i in enumerate(candidates) if y[i]), 0)
        first = candidates[0]
        per_query.append(
            dict(
                mode=mode,
                query=j,
                first_index=grouped[j][0],
                n_candidates=len(candidates),
                answerable=int(j in answerable),
                first_correct_rank=rank,
                top_index=first,
                top_score=z[first],
                top_correct=y[first],
                priority=reverse[j],
                selected_25=int(reverse[j] <= N // 4),
            )
        )
    hits = {q["query"] for q in per_query if q["top_correct"]}
    assert hits <= answerable
    reciprocal = math.fsum(1 / q["first_correct_rank"] for q in per_query if q["answerable"])
    metrics = dict(
        mode=mode,
        candidates=M,
        questions=N,
        answerable=npos,
        correct_first=len(hits),
        accuracy_first=len(hits) / npos,
        mrr=reciprocal / npos,
        bytes=p["bytes"],
        cpu=p["run_cpu"],
        cpu_ms_per_pair=1000 * p["run_cpu"] / M,
        create_cpu=p["create_cpu"],
        peak_MiB=p["peak_MiB"],
        truncated=trial["inputs"]["truncated"],
    )
    policy = []
    states = {}

    def add(name, cutoff, kept):
        right = hits & kept
        errors = kept - right
        impossible = invalid & kept
        states[name] = (kept, right, impossible)
        policy.append(
            dict(
                mode=mode,
                policy=name,
                threshold=cutoff,
                retained=len(kept),
                coverage=len(kept) / N,
                correct=len(right),
                incorrect=len(errors),
                wrong_candidate=len(errors - impossible),
                absent_issued=len(impossible),
                absent_total=len(invalid),
                absent_rate=len(impossible) / len(invalid),
                precision=len(right) / len(kept) if kept else "",
                recall=len(right) / npos,
            )
        )

    for share in BUDGETS:
        add("k" + str(share), "", set(priority[: N * share // 100]))
    if mode in ("u8", "pair"):
        cutoffs = json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"][mode]
        for rule in ("default", "accuracy", "fpr"):
            cut = cutoffs[rule]["threshold"]
            add(rule, cut, {j for j, c in enumerate(order) if z[c[0]] >= cut})
    # For each resample, sort the multiplicities by confidence and admit exactly K copies.
    capacities = np.minimum(np.cumsum(sample[:, priority], axis=1, dtype=np.int32), N // 4)
    copies = np.diff(capacities, axis=1, prepend=np.zeros((len(sample), 1), np.int32))
    assert (copies.sum(axis=1) == N // 4).all()
    correct = np.array([int(j in hits) for j in priority], np.int32)
    boot = copies @ correct
    return metrics, per_query, policy, states, boot


def compare(mode, base, policy, a, b):
    chosen, correct, absent = a
    prior, orig, null = b
    return dict(
        mode=mode,
        reference=base,
        policy=policy,
        retained=len(chosen),
        reference_retained=len(prior),
        intersection=len(chosen & prior),
        new_answers=len(chosen - prior),
        dropped=len(prior - chosen),
        gained=len(correct - orig),
        lost=len(orig - correct),
        new_errors=len((chosen - correct) - (prior - orig)),
        corrected_or_dropped=len((prior - orig) - (chosen - correct)),
        new_absent=len(absent - null),
        dropped_absent=len(null - absent),
        delta_correct=len(correct) - len(orig),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="folder of blind scores from wiki_cpu.py")
    args = parser.parse_args()
    check_files("wiki_code.sha256", "wiki_plan.sha256", "fixed_local.sha256")
    OUTPUT.mkdir(exist_ok=True)
    if args.capture:
        capture(args.capture)
    data = read(OUTPUT / "raw.json.gz")
    validate(data)
    modes = data["modes"]
    with gzip.open(OUTPUT / "labels.tsv.gz", "rt", encoding="utf-8") as f:
        raw = list(csv.DictReader(f, delimiter="\t"))
    y = [int(r["answer"]) for r in raw]
    assert [int(r["idx"]) for r in raw] == list(range(M)) and set(y) == {0, 1}
    grouped = data["common"]["groups"]
    qmap = {i: j for j, g in enumerate(grouped) for i in g}
    save_rows(
        "scores.tsv.gz",
        [
            dict(
                idx=i,
                query=qmap[i],
                correct=y[i],
                **{m: data["trials"][m]["profile"]["logits"][i] for m in modes}
            )
            for i in range(M)
        ],
    )
    rng = np.random.default_rng(SEED)
    sample = rng.multinomial(N, np.full(N, 1 / N), size=BOOTSTRAP)
    metrics, questions, policies, transitions, differences = [], [], [], [], []
    results = {}
    for m in modes:
        summary, q, p, s, b = summarize(m, data["trials"][m], grouped, y, sample)
        metrics.append(summary)
        questions += q
        policies += p
        results[m] = (s, b)
    for m, ref in [("pair", k) for k in modes if k != "pair"] + [("all", "u8"), ("minilm", "u8")]:
        if m not in modes:
            continue
        after, boot = results[m]
        before, baseline = results[ref]
        for key in after:
            if key not in before:
                continue
            t = compare(m, ref, key, after[key], before[key])
            transitions.append(t)
            if key == "k25":
                lo, hi = np.quantile((boot - baseline) / (N // 4), [0.025, 0.975])
                differences.append(
                    dict(
                        mode=m,
                        reference=ref,
                        budget=N // 4,
                        extra=t["delta_correct"],
                        delta=t["delta_correct"] / (N // 4),
                        lo95=float(lo),
                        hi95=float(hi),
                    )
                )
    main_effect = differences[0]
    assert (main_effect["mode"], main_effect["reference"]) == ("pair", "u8")
    passed = main_effect["delta"] >= 0.05 and main_effect["lo95"] > 0
    superior = (
        passed and len(modes) == 4 and all(r["lo95"] > 0 for r in differences if r["mode"] == "pair")
    )
    save_rows("queries.tsv.gz", questions)
    save_rows("metrics.csv", metrics)
    save_rows("policies.csv", policies)
    save_rows("transitions.csv", transitions)
    save_rows("differences.csv", differences)
    decision = dict(
        I_transfer=passed,
        I_superior=superior,
        boot=BOOTSTRAP,
        seed=SEED,
        k=N // 4,
        n=N,
        rows=M,
        modes=modes,
        overlap=data["common"]["overlap"],
    )
    save("decision.json", decision)
    save(
        "files.json", {p.name: digest(p.read_bytes()) for p in OUTPUT.iterdir() if p.name != "files.json"}
    )
    print(json.dumps(decision, sort_keys=True))


if __name__ == "__main__":
    main()
