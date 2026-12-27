"""Cross-host control on the exact short input arrays, without any task labels."""

import argparse
import csv
import gzip
import io
import json
import os
import platform
from pathlib import Path
import time

from check_model import decisions, compare, evaluate
from cpu_multi import ORDER, PINS, digest
from cpu_probe import cpu_meta, versions

RAW = Path("cross_short.json")
TABLE = Path("cross_short.csv")
PANEL = Path("multi_results/raw.json.gz")
PAIRS = (
    ("local_s8", "remote_s8"),
    ("local_precision", "remote_precision"),
    ("local_s8", "remote_precision"),
    ("local_s8", "local_precision"),
    ("remote_s8", "remote_precision"),
    ("local_s8", "remote_fp32"),
    ("remote_s8", "remote_fp32"),
    ("remote_precision", "remote_fp32"),
)


def capture():
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import onnxruntime as ort
    from check_model_inputs import main, fetch

    results = {}

    def execute(key, model, indices, rows, pad, feed_hash):
        start = time.monotonic()
        blob = fetch(model["files"]["s8"])
        trials = {}
        for name, precision in (("s8", False), ("precision", True)):
            values, signature, metadata = evaluate(blob, rows, pad, precision)
            assert signature.hex() == feed_hash
            assert metadata["model_sha256"] == model["files"]["s8"][1]
            assert all(len(z) == model["classes"] for z in values)
            trials[name] = dict(values=values, info=metadata)
        results[key] = dict(ids=indices, feed_sha256=feed_hash, trials=trials)
        print(
            "Executed",
            key,
            len(rows),
            "rows in each mode,",
            round(time.monotonic() - start, 1),
            "s",
            flush=True,
        )

    main(emit=execute)
    result = dict(
        host=cpu_meta(),
        versions=versions(),
        python=platform.python_version(),
        ort_build=ort.get_build_info(),
        execution="CPUExecutionProvider, sequential, inter_op=1, intra_op=1, ORT_ENABLE_ALL",
        panel_sha256=digest(PANEL.read_bytes()),
        models=results,
    )
    RAW.write_text(json.dumps(result, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")


def table():
    raw = PANEL.read_bytes()
    panel = json.loads(gzip.decompress(raw))
    source = Path("multi_files.json").read_bytes()
    assert digest(source) == panel["hashes"]["multi_files.json"]
    models = json.loads(source)["models"]
    local = json.loads(RAW.read_text())
    assert local["panel_sha256"] == digest(raw)
    assert all(local["versions"][k] == v for k, v in PINS.items())
    print("Local host", local["host"]["model"], local["versions"]["onnxruntime"])
    rows = []
    for key in ORDER:
        remote = panel["models"][key]
        if "error" in remote:
            continue
        model = models[key]
        item = local["models"][key]
        assert local["ort_build"] == remote["metadata"]["ort_build"]
        groups = dict(remote["metadata"]["inputs"]["order"])
        idx = [(i, groups[i]) for i in item["ids"]]
        assert sorted({g for _, g in idx}) == sorted(set(groups.values()))[:32]
        logits = {}
        for name in ("s8", "precision", "fp32"):
            r = remote["results"][name]["short"]
            assert item["ids"] == r["ids"] and item["feed_sha256"] == r["feed_sha256"]
            logits["remote_" + name] = r["values"]
            if name != "fp32":
                t = item["trials"][name]
                assert t["info"]["model_sha256"] == model["files"]["s8"][1]
                assert t["info"]["session_precision"] == int(name == "precision")
                assert all(len(z) == model["classes"] for z in t["values"])
                logits["local_" + name] = t["values"]
        rank = model["task"] == "wiki"
        answers = {k: decisions(idx, values, rank, 1) for k, values in logits.items()}
        for a, b in PAIRS:
            stats = compare(answers[a], answers[b], rank)
            maximum = max(
                abs(v - u)
                for x, y in zip(logits[a], logits[b], strict=True)
                for v, u in zip(x, y, strict=True)
            )
            rows.append(
                dict(
                    model=key,
                    method=a,
                    reference=b,
                    n_input_rows=len(idx),
                    **stats,
                    max_abs_logit_change=maximum
                )
            )
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    print("Checked", len(rows), "comparisons on identical short input arrays.")
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", action="store_true", help="fetch verified S8 weights in memory and execute on this CPU"
    )
    args = parser.parse_args()
    for path in ["cross_short_plan.sha256", "cross_short_code.sha256"]:
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    if args.capture:
        capture()
        TABLE.write_text(table())
    else:
        assert TABLE.read_text() == table()


if __name__ == "__main__":
    main()
