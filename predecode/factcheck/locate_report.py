"""Recheck both activation screens and the independently chosen target identities."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from batch_common import digest

OUT = Path("locate_results")


def rows(d):
    assert set(d) == {"ids", "checks", "peak_MiB"}
    assert len(d["ids"]) == len(set(d["ids"])) == 32 and all(isinstance(v, int) for v in d["ids"])
    for path in (
        "activation_results/raw.json.gz",
        "batch_results/raw.json.gz",
        "quant_results/raw.json.gz",
    ):
        source = json.loads(gzip.decompress(Path(path).read_bytes()))
        for s in ([source] if "rows" in source else (source["cal"], source["test"])):
            assert not set(d["ids"]) & set(s["rows"]["ids"])
    with gzip.open("multi_results/labels.tsv.gz", "rt", encoding="utf-8") as f:
        ids = [int(r["idx"]) for r in csv.DictReader(f, delimiter="\t") if r["task"] == "qnli"]
    assert len(ids) == 1024 and not set(d["ids"]) & set(ids)
    choice = json.loads(Path("channel_results/selection.json").read_text())
    target = {(int(k), v[0]) for k, v in choice["choices"]["one"].items()}
    assert target == {(53, 573), (59, 1427)}
    result = []
    assert set(d["checks"]) == {"fiction", "qnli"}
    for kind, info in d["checks"].items():
        assert set(info) == {"input_sha256", "results"}
        run = info["results"]
        assert set(run) == {
            "model_sha256",
            "tokenizer_sha256",
            "ort",
            "rows",
            "truncated",
            "changed",
            "max_delta",
            "stable",
            "control_cpu",
            "measure_cpu",
            "total_cpu",
            "flagged",
            "groups",
        }
        assert run["model_sha256"] == choice["source"] and run["rows"] == 32
        assert (
            run["tokenizer_sha256"] == "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"
        )
        assert len(run["groups"]) == len({r["group"] for r in run["groups"]}) == 50
        chosen = set()
        for row in run["groups"]:
            assert set(row) == {
                "group",
                "first_product",
                "channel",
                "maximum",
                "runner_up",
                "second",
                "ratio",
                "step",
                "nonzero",
                "killed",
                "rate",
                "flag",
            }
            assert row["first_product"].startswith(("/electra/", "/classifier/"))
            assert row["rate"] == row["killed"] / row["nonzero"]
            assert 0 <= row["rate"] <= 1 and row["maximum"] >= row["second"] > 0
            assert row["ratio"] == row["maximum"] / row["second"]
            flagged = row["rate"] >= 0.90 and row["ratio"] >= 10
            assert flagged == row["flag"]
            if flagged:
                chosen.add((row["group"], row["channel"]))
        assert set(map(tuple, run["flagged"])) == chosen
        stable = run["changed"] == 0 and run["max_delta"] <= 0.001
        assert run["stable"] == stable
        first, second = sorted(run["groups"], key=lambda x: (-x["step"], x["group"]))[:2]
        result.append(
            dict(
                sample=kind,
                passed=int(stable and chosen == target),
                n=run["rows"],
                truncated=run["truncated"],
                flagged=len(chosen),
                matched=len(chosen & target),
                first_step_group=first["group"],
                second_step_group=second["group"],
                changed=run["changed"],
                max_logit_delta=run["max_delta"],
                control_cpu=run["control_cpu"],
                measure_cpu=run["measure_cpu"],
                total_cpu=run["total_cpu"],
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for p in ("locate_code.sha256", "locate_plan.sha256"):
        for line in Path(p).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha
    file = args.capture or OUT / "probe.json"
    data = file.read_bytes()
    result = rows(json.loads(data))
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=result[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(result)
    verdict = (
        json.dumps(
            dict(L_localized=all(r["passed"] for r in result), source_sha256=digest(data)), indent=2
        )
        + "\n"
    )
    if args.capture:
        OUT.mkdir(exist_ok=True)
        (OUT / "probe.json").write_bytes(data)
        (OUT / "summary.csv").write_text(text.getvalue())
        (OUT / "decision.json").write_text(verdict)
    assert (OUT / "summary.csv").read_text() == text.getvalue()
    assert (OUT / "decision.json").read_text() == verdict
    print("Verified both searches for large channels.")


if __name__ == "__main__":
    main()
