"""Private CPU run. Downloads open ELECTRA exports and QNLI with SHA-256 checks.

Uses calibration outputs to choose two groups without original weights. Ground-truth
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

BUNDLE = {
  "batch_common.py": [
    "de2821f0923ccf014f2cc475906eb766e5a2c825d3ae7ed0b017266dd3177b40",
    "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"
  ],
  "batch_engine.py": [
    "811c79b0fe8369a016429192dcd034a3047656669d12fe93e976cb9669e63e6a",
    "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"
  ],
  "multi_files.json": [
    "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"
  ],
  "quant_common.py": [
    "97744bdfc48fa54056c51761ab2c73a1f8d9c3a0340113547b493b34ff525d84",
    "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"
  ],
  "quant_engine.py": [
    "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"
  ],
  "restore_u8.py": [
    "10b76b8abe7914b7c91c011bd41a4e884136069997154c1a750a7f7bfd1d399a",
    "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"
  ]
}
PINS = {
  "flatbuffers": "25.12.19",
  "onnx": "1.20.1",
  "onnxruntime": "1.24.4",
  "tokenizers": "0.22.2"
}
KAGGLE = Path("/kaggle/working").is_dir()
ROOT = Path("/kaggle/working") if KAGGLE else Path(__file__).resolve().parent
TEMP = Path("/kaggle/temp") if KAGGLE else ROOT / "cache" / "tmp"
OUT = ROOT if KAGGLE else ROOT / "cache" / "quant_output"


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
        [sys.executable, "-B", "-u", "quant_engine.py", *map(str, args)], cwd=folder, env=env, check=True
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
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="activation_") as folder:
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
        for section in ("host", "groups"):
            assert data["cal"][section] == data["test"][section]
            data[section] = data["cal"].pop(section)
            del data["test"][section]
        assert data["host"]["hashes"] == {k: v[0] for k, v in BUNDLE.items()}
        assert not set(data["cal"]["rows"]["ids"]) & set(data["test"]["rows"]["ids"])
        data.update(workers=workers, timing=elapsed, wall_seconds=time.monotonic() - start)
        dest = OUT / "cpu_quant.json.gz"
        with gzip.open(dest, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        print(
            "Finished", dest.name, digest(dest.read_bytes()), round(data["wall_seconds"], 1), "s", flush=True
        )


if __name__ == "__main__":
    main()
