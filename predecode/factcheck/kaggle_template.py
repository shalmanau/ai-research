"""Public-only label-blind NLI and TinyLettuce extraction. Internet must be enabled.

Default on Kaggle: up to four CPU workers. Set FACTCHECK_TINY_GPU=1 for the
optional TinyLettuce GPU phase on up to two T4s. Quantized NLI always uses CPU.
No model fitting or metric selection. Only a compressed score file and its
manifest are stored in /kaggle/working. Author-supplied code is embedded below.
"""

import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

BUNDLE = {}
PINS = {
    "onnxruntime": "1.24.4",
    "flatbuffers": "25.12.19",
    "pysbd": "0.3.4",
    "tokenizers": "0.22.2",
    "transformers": "4.57.6",
    "huggingface-hub": "0.36.2",
    "safetensors": "0.8.0",
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pkg_versions():
    ans = {}
    for pkg in [*PINS, "numpy", "torch"]:
        try:
            ans[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ans[pkg] = "missing"
    return ans


def call(*args, capture=False):
    return subprocess.run(
        [sys.executable, "-B", "-u", *args], check=True, capture_output=capture, text=True
    ).stdout


def run():
    start = time.monotonic()
    on_kaggle = Path("/kaggle/working").is_dir()
    smoke = "--smoke" in sys.argv
    if not on_kaggle and not smoke:
        raise RuntimeError(
            "Outside Kaggle run 'source env.sh && python kaggle_factcheck_cpu.py --smoke' inside the project."
        )
    project = Path.cwd()
    out = Path("/kaggle/working") if on_kaggle else project / "cache" / "remote_smoke"
    tmpbase = Path("/kaggle/temp") if on_kaggle else project / "cache" / "tmp"
    out.mkdir(exist_ok=True, parents=True)
    tmpbase.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(prefix="fc_", dir=tmpbase))
    os.chdir(work)
    if not BUNDLE:
        raise ValueError("Use the generated kaggle_factcheck_cpu.py")
    for name, payload in BUNDLE.items():
        Path(name).write_text(payload, encoding="utf-8")
    cache = work / "cache"
    for sub in ("deps", "tmp", "hf", "user"):
        (cache / sub).mkdir(exist_ok=True, parents=True)
    for k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[k] = "1"
    os.environ.update(
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_TF="0",
        USE_FLAX="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        TMPDIR=str(cache / "tmp"),
        XDG_CACHE_HOME=str(cache / "user"),
        HF_HOME=str(cache / "hf"),
        PYTHONPATH=os.pathsep.join([str(cache / "deps"), str(work), os.environ.get("PYTHONPATH", "")]),
    )
    if on_kaggle:
        old = pkg_versions()
        need = [f"{k}=={v}" for k, v in PINS.items() if old[k] != v]
        if need:
            call(
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-deps",
                "--no-cache-dir",
                "--no-compile",
                "--target",
                str(cache / "deps"),
                *need,
            )
    else:
        # Local smoke reuses verified public files and dependencies, never the labeled cache.
        for rel in json.loads(Path("fixtures.json").read_text()):
            target = cache / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            os.link(project / "cache" / rel, target)
    sys.path.insert(0, str(cache / "deps"))
    versions = pkg_versions()
    assert all(versions[k] == v for k, v in PINS.items()), versions
    print("Runtime", platform.python_version(), versions, flush=True)
    call("get_data.py")
    call("-c", "from corpus import prepare; prepare(blind=True)")
    backend = "cpu"
    gpu_count = 0
    if on_kaggle and os.environ.get("FACTCHECK_TINY_GPU") == "1":
        gpu_count = min(
            2, int(call("-c", "import torch; print(torch.cuda.device_count())", capture=True).strip())
        )
        backend = "cuda" if gpu_count else "cpu"
    os.environ["FACTCHECK_TINY_GPU"] = "1" if gpu_count else "0"
    cpus = min(4, len(os.sched_getaffinity(0))) if on_kaggle else 1
    print("CPU workers", cpus, "TinyLettuce backend", backend, "GPU workers", gpu_count, flush=True)
    phases = []
    emitted = []
    for phase in ("nli", "tiny"):
        workers = gpu_count if phase == "tiny" and gpu_count else cpus
        phase_start = time.monotonic()
        children = []
        for i in range(workers):
            children.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "blind_worker.py",
                        phase,
                        str(i),
                        str(workers),
                        "smoke" if smoke else "full",
                    ]
                )
            )
        exits = [child.wait() for child in children]
        if any(exits):
            raise RuntimeError(f"{phase} workers failed: {exits}")
        phases.append(dict(phase=phase, workers=workers, wall_seconds=time.monotonic() - phase_start))
        emitted.extend(cache / f"{phase}_{i}.jsonl.gz" for i in range(workers))
        print("Completed phase", phases[-1], flush=True)
    dest = out / "factcheck_blind.jsonl.gz"
    counts = {}
    with gzip.open(dest, "wb", compresslevel=5) as w:
        for p in emitted:
            with gzip.open(p, "rb") as f:
                for line in f:
                    obj = json.loads(line)
                    key = obj["phase"] + "_" + obj["split"]
                    counts[key] = counts.get(key, 0) + len(obj["scores"])
                    w.write(line)
    meta = dict(
        mode="smoke" if smoke else "full",
        versions=versions,
        python=platform.python_version(),
        backend=backend,
        phases=phases,
        sentences=counts,
        elapsed=time.monotonic() - start,
        source_hashes={k: sha(k) for k in sorted(BUNDLE)},
        idf_hash=sha(cache / "idf.json"),
        score_hash=sha(dest),
        bytes=dest.stat().st_size,
    )
    (out / "factcheck_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print("Done", counts, meta["bytes"], "bytes", round(meta["elapsed"], 1), "s", flush=True)


if __name__ == "__main__":
    run()
