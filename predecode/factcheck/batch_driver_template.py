"""Private CPU run. Downloads open ELECTRA exports and QNLI with SHA-256 checks.

Uses the calibration predictions only to choose two projections. Ground-truth
columns never enter the computation. On Kaggle one CPU script runs three
single-threaded processes. On other Linux machines execution is sequential.
No text, model graphs or external credentials are included in the output.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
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
PINS = {}
KAGGLE = Path("/kaggle/working").is_dir()
ROOT = Path("/kaggle/working") if KAGGLE else Path(__file__).resolve().parent
TEMP = Path("/kaggle/temp") if KAGGLE else ROOT / "cache" / "tmp"
OUT = ROOT if KAGGLE else ROOT / "cache" / "batch_output"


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


def run(folder, env, *args):
    subprocess.run(
        [sys.executable, "-B", "-u", "batch_engine.py", *map(str, args)], cwd=folder, env=env, check=True
    )


def main():
    if KAGGLE:
        smoke = False
        workers = min(3, len(os.sched_getaffinity(0)))
    else:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument(
            "--smoke",
            action="store_true",
            help="verify graph construction and shapes without retaining any logits",
        )
        smoke = p.parse_args().smoke
        workers = 1
    assert BUNDLE and PINS
    TEMP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="qnli_") as folder:
        folder = Path(folder)
        env = prepare(folder)
        if smoke:
            run(folder, env, "smoke")
            return
        print("Workers", workers, flush=True)
        run(folder, env, "setup")
        elapsed = {}
        for stage in ("cal", "test"):
            since = time.monotonic()
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(run, folder, env, stage, k, workers) for k in range(workers)]
                for job in jobs:
                    job.result()
            run(folder, env, "collect", stage, workers)
            elapsed[stage] = time.monotonic() - since
            print("Finished", stage, round(elapsed[stage], 1), "s", flush=True)
        data = {
            name: json.loads((folder / (name + ".json")).read_text()) for name in ("cal", "test", "choice")
        }
        for section in ("host", "projections"):
            assert data["cal"][section] == data["test"][section]
            data[section] = data["cal"].pop(section)
            del data["test"][section]
        assert data["host"]["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
        assert not set(data["cal"]["rows"]["ids"]) & set(data["test"]["rows"]["ids"])
        data.update(workers=workers, timing=elapsed, wall_seconds=time.monotonic() - start)
        dest = OUT / "cpu_batch.json.gz"
        with gzip.open(dest, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        print(
            "Finished", dest.name, digest(dest.read_bytes()), round(data["wall_seconds"], 1), "s", flush=True
        )


if __name__ == "__main__":
    main()
