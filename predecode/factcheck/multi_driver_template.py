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

BUNDLE = {}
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
