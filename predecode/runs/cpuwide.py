"""Stand-alone, label-blind CPU panel for a private Kaggle Script or Linux host.

Six public models, up to three independent single-threaded CPU sessions at once
on Kaggle. Model and dataset payloads are SHA-256 verified before use. The only
output is a gzip archive of numeric scores, identifiers and technical metadata.
No labels are read in this program. Network access is required for public data,
checked model weights, tokenizers and any missing pinned Python dependencies.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

BUNDLE = {
  "multi_files.json": [
    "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"
  ],
  "multi_worker.py": [
    "f35f236334a902c22c4fe51e6836c1cdd9a663d4989480463434c0727f48fb1e",
    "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"
  ]
}
PINS = {"onnxruntime": "1.24.4", "flatbuffers": "25.12.19", "tokenizers": "0.22.2"}
ORDER = ["wiki_minilm", "qnli_electra", "rte_deberta", "mrpc_roberta", "sst_distilbert", "wiki_tinybert"]
KAGGLE = Path("/kaggle/working").is_dir()
ROOT = Path("/kaggle/working") if KAGGLE else Path(__file__).resolve().parent
OUT = ROOT if KAGGLE else ROOT / "cache" / "multi_output"
TEMP = Path("/kaggle/temp") if KAGGLE else ROOT / "cache" / "tmp"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def installed(k):
    try:
        return importlib.metadata.version(k)
    except importlib.metadata.PackageNotFoundError:
        return None


def prepare(folder):
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        env[name] = "1"
    env.update(
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        TMPDIR=str(folder),
        XDG_CACHE_HOME=str(folder / "xdg"),
    )
    if KAGGLE:
        dep = folder / "deps"
        missing = [f"{k}=={v}" for k, v in PINS.items() if installed(k) != v]
        if missing:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--no-cache-dir",
                    "--no-compile",
                    "--disable-pip-version-check",
                    "--target",
                    str(dep),
                    *missing,
                ],
                cwd=folder,
                env=env,
                check=True,
            )
        env["PYTHONPATH"] = str(dep) + os.pathsep + env.get("PYTHONPATH", "")
    for filename, (expected, packed) in BUNDLE.items():
        b = zlib.decompress(base64.b64decode(packed))
        assert digest(b) == expected
        (folder / filename).write_bytes(b)
    return env


def run(key, folder, env, smoke):
    t = time.monotonic()
    print("Starting", key, flush=True)
    job = subprocess.run(
        [sys.executable, "-B", "-u", "multi_worker.py", key, "smoke" if smoke else "full"],
        cwd=folder,
        env=env,
        check=False,
    )
    if job.returncode:
        return dict(error=int(job.returncode), wall=time.monotonic() - t)
    with gzip.open(folder / (key + ".json.gz"), "rt", encoding="utf-8") as f:
        d = json.load(f)
    meta = d["metadata"]
    assert meta["worker_sha256"] == BUNDLE["multi_worker.py"][0]
    assert meta["manifest_sha256"] == BUNDLE["multi_files.json"][0]
    assert meta["model"] == key and meta["smoke"] == smoke
    assert all(meta["versions"][k] == v for k, v in PINS.items())
    return d


def main():
    if KAGGLE:
        selected, smoke, n_workers = ORDER, False, min(3, len(os.sched_getaffinity(0)))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument("--model", nargs="+", choices=ORDER, default=ORDER)
        p.add_argument(
            "--smoke",
            action="store_true",
            help="exercise first and last batches without storing output logits",
        )
        args = p.parse_args()
        selected, smoke, n_workers = args.model, args.smoke, 1
    assert BUNDLE
    OUT.mkdir(exist_ok=True, parents=True)
    TEMP.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    records = {}
    mode = "smoke" if smoke else "full"
    dest = OUT / ("cpu_multi_smoke.json.gz" if smoke else "cpu_multi.json.gz")
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="panel_") as folder:
        folder = Path(folder)
        env = prepare(folder)
        print("Workers", n_workers, "mode", mode, "manifest", BUNDLE["multi_files.json"][0], flush=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            jobs = {pool.submit(run, k, folder, env, smoke): k for k in selected}
            for job in as_completed(jobs):
                key = jobs[job]
                records[key] = job.result()
                output = dict(
                    mode=mode,
                    workers=n_workers,
                    selected=selected,
                    elapsed=time.monotonic() - t0,
                    hashes={k: v[0] for k, v in BUNDLE.items()},
                    models=records,
                )
                tmp = dest.with_suffix(".tmp")
                with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=5) as f:
                    json.dump(output, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
                tmp.replace(dest)
                print(
                    "Stored",
                    key,
                    len(records),
                    "of",
                    len(selected),
                    "elapsed",
                    round(output["elapsed"], 1),
                    flush=True,
                )
    failures = {k: v["error"] for k, v in records.items() if "error" in v}
    print("Completed", dest.name, digest(dest.read_bytes()), "failures", failures, flush=True)


if __name__ == "__main__":
    main()
