"""Portable CPU deployment control. Runs unchanged locally or as a private Kaggle Script.

The only data downloaded are the pinned public validation split of RTE and three
official exports plus tokenizer of one classifier. No RTE labels or source text
are included in the output. Reference projections are tiny, author-generated
fixtures, not downloaded executable code. Every model runs with a single
ORT CPU thread. Inputs are hashed before using them on either machine.
"""

import base64
from collections import Counter
import gc
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

PROJECTION = {
  "s8_dynamic": {
    "compressed_b64": "eJzt2MFOg0AQBmAGsF0monTV6MkQToaDD+Cl6WqaQOzBm/WCC1kVrWDo9tBexAfw7rGv4pMpUvoSZg6TL/mzO3P/GePOg8x09qSyl4uvAM8RbjmMeF8m80zOFO/JZKWqMji6WhbyNc9uFrLQ+Upd54WSFZ4hjBAEds+wl7ZyiAJ3IvVkMYsKrR5VhccIEYdxYF/KuQ4dNHV5Amsw8RS3x7Cfdld3WgKr+Y8cYYybgMO0zTjPN1uTt6p8VpnOyyL89FkNzPcsASKu/feP+/XwG35IkiRJkiRJkiRJkvy/hq5nia6OiMEIBx6Ibb8Q24ZRD+8O/8qOfXQZcAdN5qPFakgPEKZ8D3eblLVpM8JGwxv8AqdoSEk=",
    "sha256": "3fc9a213d8d8972b1f45bd44c6f2a180a97937303ab4177bf5c504f3e8c748fe"
  },
  "s8_raw": {
    "compressed_b64": "eJzt2DEOgkAQBVAHDBkmorh6ALQyHMHGsJ0kHkAbhM2qqAFDsLERD2Bt61U8mRLlFGaKyZv/j/ARhb2JVal2Wh2mjxFNCAICSVYcXXSRk5V8FbAcO4u4XJyP86zUW10Ikf6e6FTke63KNM/8u4cVoOeaEmRYedfb+jl7wZtlWZZlWZZlWZZl2f/Vd1xTNgtCCK06GrIZFuq4GhIEokcOGsImAz0ysYJkQLAUXeqgJfDb1ifb1HL7HwLRJjo=",
    "sha256": "f71f74bc5ce0e696be16084d7ac7d856e2043cfee97a392cd2442984194d9a7c"
  },
  "u8_dynamic": {
    "compressed_b64": "eJzt2DFOw0AQBdCMY5L1CIOzgKBClivkggPQIC8oki1S0BEaa71awBBs5GyKpMEcgJ6Sm3AVbgLGcS6Bphg96Wt3pv+McedOKqMetHo6+wjwFOGGQ8SHMp0rOdN8INOVrsrg4HJZyOdcXS9kYfKVvsoLLSs8QYgQBHbPcJC1cogDdyLNZDGLC6PvdYWHCDGHcWBfyLkJHbRMeQSfYOExbo7hMOuubrUE/eY/coQxrgMO0zbjPF9vTV+q8lErk5dF+O6zGpjvWQJEUvs/8O1/RW+vJEmSJEmSJEmSJEn+X0PXs0RXRyRQhyMPxKZfSOxerz6/3f8rO3bRZcAdtJiPfVZDtocw5Tu43aSsTZsRNva80S+5ekjH",
    "sha256": "3b1948aee60d4ea6910786b481de6a1dd12683fd253158a5f50430ac7151d606"
  },
  "u8_raw": {
    "compressed_b64": "eJzt2MENgkAQBVAHDRkmorhawOrJUII39iYJBeCFAFkVNWAIXryIBXi2HFuxEzVAFWYOk/f/L2EQhbWN0yrd6/S4es5pSeARKDLj6KrLgsykUUC4sIO4Ci6ndV7pnS6FyNoQncvioNMqK3L3IbEGlI6hQPm1/MBbvrz7jWVZlmVZlmVZlmXZ/9W1HUN1HwQf6rbGXe1tZgSeGJONhrDIQEl9rCGZEoRiREM0BTbr79SAes7kCxLrJrg=",
    "sha256": "9f7c2cd9339710679bc6516dcc823f7a1f8cc8319b9b21ffb4c60cd8dcf2575e"
  }
}
SCRIPT = Path(__file__).resolve()
KAGGLE = Path("/kaggle/working").is_dir()
OUT = Path("/kaggle/working") if KAGGLE else SCRIPT.parent / "cache" / "portability"
ROOT = "https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
RTE = "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/rte/validation-00000-of-00001.parquet"
FILES = {
    "rte": (RTE, "fb2aa2e04f551133ba663617a15ae133dc22b0f6a969bc0629b5ea6003ee9cf8", 69020),
    "tokenizer": (
        ROOT + "/tokenizer.json",
        "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6",
        1356048,
    ),
    "s8": (
        ROOT + "/onnx/model_qint8_avx512_vnni.onnx",
        "449024a8711a3e655cad410cb2192158f9897fc2a32b65dbb817922351150db7",
        82823065,
    ),
    "u8": (
        ROOT + "/onnx/model_quint8_avx2.onnx",
        "44391a5241a62e0083c1a8899a71e69a092b95aea5ba89e14062925468eceac7",
        82823063,
    ),
    "fp32": (
        ROOT + "/onnx/model.onnx",
        "807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3",
        328649957,
    ),
}
PINS = {"onnxruntime": "1.24.4", "flatbuffers": "25.12.19", "tokenizers": "0.22.2"}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checksum(x):
    return digest(json.dumps(x, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode())


def public_file(key):
    url, expected, size = FILES[key]
    cached = (
        SCRIPT.parent
        / "cache"
        / "nli"
        / ("onnx/model_qint8_avx512_vnni.onnx" if key == "s8" else "tokenizer.json")
    )
    if not KAGGLE and key in ("s8", "tokenizer") and cached.exists():
        obj = cached.read_bytes()
    else:
        for i in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as fd:
                    obj = fd.read()
                if len(obj) != size:
                    raise OSError("Incomplete public file")
                break
            except OSError:
                if i == 2:
                    raise
    if len(obj) != size or digest(obj) != expected:
        raise ValueError(f"{key} SHA-256 mismatch")
    return obj


def versions():
    result = {}
    for pkg in [*PINS, "numpy", "pyarrow"]:
        try:
            result[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            result[pkg] = "missing"
    return result


def cpu_meta():
    src = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = {
        line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
        for line in src.splitlines()
        if ":" in line
    }
    isa = [f for f in fields.get("flags", "").split() if f.startswith(("avx", "sse", "amx", "fma", "xsave"))]
    return {"machine": platform.machine(), "model": fields.get("model name", "unknown"), "flags": isa}


def encode():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    tab = pq.ParquetFile(pa.BufferReader(public_file("rte"))).read(
        columns=["idx", "sentence1", "sentence2"], use_threads=False
    )
    rows = tab.to_pylist()
    assert len(rows) == len({r["idx"] for r in rows}) == 277
    pairs = [(r["sentence1"], r["sentence2"]) for r in rows]
    tok = Tokenizer.from_str(public_file("tokenizer").decode())
    tok.no_padding()
    tok.enable_truncation(max_length=256)
    enc = tok.encode_batch(pairs)
    assert len({len(t.ids) for t in enc}) > 1
    assert all(all(t.attention_mask) for t in enc)
    for i, t in enumerate(enc):
        assert t.ids == tok.encode(*pairs[i]).ids
    # This is the same sort, batch size, right-padding and mask as in nli.py.
    order = sorted(range(len(enc)), key=lambda i: len(enc[i].ids))
    clean = [dict(idx=int(rows[i]["idx"]), ids=enc[i].ids) for i in order]
    info = dict(
        n=len(rows),
        ordered_input_sha256=checksum(rows),
        token_ids_sha256=checksum(clean),
        offset_sequence_sha256=checksum(
            [[rows[i]["idx"], enc[i].offsets, enc[i].sequence_ids] for i in order]
        ),
        n_truncated=sum(bool(t.overflowing) for t in enc),
        input_length=[min(len(e.ids) for e in enc), max(len(e.ids) for e in enc)],
    )
    return clean, info


def open_session(blob, level):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cfg.add_session_config_entry("session.inter_op.allow_spinning", "0")
    cfg.enable_profiling = True
    cfg.profile_file_prefix = str(Path.cwd() / ("graph_" + str(time.time_ns())))
    return ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])


def profile(sess, level):
    f = Path(sess.end_profiling())
    doc = json.loads(f.read_text())
    ops = [e["args"]["op_name"] for e in doc if e.get("cat") == "Node" and e.get("args", {}).get("op_name")]
    hosts = sorted({e.get("args", {}).get("provider", "") for e in doc if e.get("cat") == "Node"})
    names = [[n.name, n.type, n.shape] for n in sess.get_inputs()]
    if f.parent == Path.cwd():
        f.unlink()
    return dict(
        level=level,
        operators=dict(Counter(ops)),
        operator_order_sha256=checksum(ops),
        executed_providers=hosts,
        inputs=names,
        output_names=[n.name for n in sess.get_outputs()],
    )


def stress_test():
    import numpy as np

    # Unit input scale, exact representation for both weight encodings.
    a = np.tile(
        np.array([0, 32, 63, 95, 126, 127, 128, 129, 160, 192, 200, 220, 224, 240, 254, 255], dtype=np.int32),
        2,
    )
    a = np.repeat(a[:, None], 128, axis=1)
    b = np.tile(np.array([127, -127, 96, -96, 63, -63, 1, -1], dtype=np.int32), (128, 4))
    exact = a @ b
    partial = (a[:, None, :] * b.T[None, :, :]).reshape(32, 32, 64, 2).sum(-1)
    clipped = np.clip(partial, -32768, 32767).sum(-1)
    sensitive = exact != clipped
    results = {}
    for label, record in sorted(PROJECTION.items()):
        blob = zlib.decompress(base64.b64decode(record["compressed_b64"]))
        assert digest(blob) == record["sha256"]
        dynamic = label.endswith("dynamic")
        feed = {"X": a.astype(np.float32)} if dynamic else {"A": a.astype(np.uint8)}
        for level in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
            sess = open_session(blob, level)
            out = sess.run(None, feed)[0].astype(np.float64)
            assert out.shape == exact.shape and np.isfinite(out).all()
            info = profile(sess, level)
            results[label + "_" + level] = dict(
                profile=info,
                graph_sha256=digest(blob),
                total=int(exact.size),
                sensitive=int(sensitive.sum()),
                exact_mismatch=int((out != exact).sum()),
                safe_mismatch=int(((out != exact) & ~sensitive).sum()),
                saturated_matches=int(((out == clipped) & sensitive).sum()),
                max_error=float(abs(out - exact).max()),
                extreme_pair=[float(out[-1, 0]), float(out[-1, 1])],
                output_hash=checksum(out.tolist()),
            )
            del sess
    return results


def run_scenario(blob, level, items):
    import numpy as np

    sess = open_session(blob, level)
    input_names = {n.name for n in sess.get_inputs()}
    assert input_names == {"input_ids", "attention_mask"}
    info = None

    pad_width = max(len(row["ids"]) for row in items)

    def run(rowset, extra_padding=False, invalid_mask=False):
        nonlocal info
        length = pad_width if extra_padding else max(len(row["ids"]) for row in rowset)
        ids = np.ones((len(rowset), length), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, row in enumerate(rowset):
            ids[i, : len(row["ids"])] = row["ids"]
            mask[i, : len(row["ids"])] = 1
        for i, row in enumerate(rowset):
            assert ids[i][mask[i] == 1].tolist() == row["ids"]
            assert np.all(ids[i][mask[i] == 0] == 1)
        if invalid_mask:
            assert extra_padding
            mask.fill(1)
        feeds = {"input_ids": ids, "attention_mask": mask}
        logits = sess.run(None, feeds)[0].astype(np.float64)
        if info is None:
            info = profile(sess, level)
        assert logits.shape == (len(rowset), 3) and np.isfinite(logits).all()
        ans = []
        for i, row in enumerate(rowset):
            sig = digest(ids[i].astype("<i8").tobytes() + mask[i].astype("<i8").tobytes())
            ans.append([row["idx"], sig, *logits[i].tolist()])
        return ans

    batches = [items[i : i + 6] for i in range(0, len(items), 6)]
    sub = batches[::7]
    main = batches if level == "ORT_ENABLE_ALL" else sub
    result = dict(batched=[r for batch in main for r in run(batch)])
    if level == "ORT_ENABLE_ALL":
        result["repeat"] = [r for batch in sub for r in run(batch)]
        result["single"] = [r for batch in sub for item in batch for r in run([item])]
        result["wide"] = [r for batch in sub for r in run(batch, extra_padding=True)]
        result["bad_mask"] = [r for batch in sub for r in run(batch, extra_padding=True, invalid_mask=True)]
    result["profile"] = info
    del sess
    gc.collect()
    return result


def worker(which):
    t0 = time.monotonic()
    t_cpu = time.process_time()
    stored = json.loads(Path("tokens.json").read_text())
    model = public_file(which)
    print("verified model", which, len(model), flush=True)
    records = {"sha256": digest(model), "variant": which}
    for level in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
        records[level] = run_scenario(model, level, stored)
        print(which, level, len(records[level]["batched"]), "pairs", flush=True)
    records.update(
        wall=time.monotonic() - t0,
        cpu=time.process_time() - t_cpu,
        max_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    Path(f"{which}.json").write_text(json.dumps(records, allow_nan=False))


def launch():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    tempbase = Path("/kaggle/temp") if KAGGLE else SCRIPT.parent / "cache" / "tmp"
    tempbase.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=tempbase, prefix="probe_") as folder:
        scratch = Path(folder)
        os.chdir(scratch)
        os.environ.update(TMPDIR=str(scratch), XDG_CACHE_HOME=str(scratch / "user"))
        dep = scratch / "deps"
        if KAGGLE:
            old = versions()
            need = [f"{k}=={v}" for k, v in PINS.items() if old[k] != v]
            if need:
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
                        *need,
                    ],
                    check=True,
                )
            sys.path.insert(0, str(dep))
            os.environ["PYTHONPATH"] = str(dep) + os.pathsep + os.environ.get("PYTHONPATH", "")
        v = versions()
        assert all(v[k] == value for k, value in PINS.items()), v
        import onnxruntime as ort

        host = cpu_meta()
        print("runtime", v, platform.python_version(), host, flush=True)
        meta = dict(
            script_sha256=digest(SCRIPT.read_bytes()),
            versions=v,
            python=platform.python_version(),
            host=host,
            ort_build=ort.get_build_info(),
            ort_providers=ort.get_available_providers(),
            execution="CPUExecutionProvider, sequential, inter_op=1, intra_op=1",
            models=FILES,
        )
        stress = stress_test()
        print("exact mismatch counts", [(k, v["exact_mismatch"]) for k, v in stress.items()], flush=True)
        if "--projection-only" in sys.argv and not KAGGLE:
            return
        tokens, meta["inputs"] = encode()
        Path("tokens.json").write_text(json.dumps(tokens))
        print("input checksums", meta["inputs"], flush=True)
        models = {}
        requested = ["s8", "u8", "fp32"]
        if not KAGGLE and "--only" in sys.argv:
            requested = [sys.argv[sys.argv.index("--only") + 1]]
            assert requested[0] in ("s8", "u8", "fp32")
        for model in requested:
            subprocess.run([sys.executable, "-B", "-u", str(SCRIPT), "--worker", model], check=True)
            records = json.loads(Path(f"{model}.json").read_text())
            models[model] = records
            meta["elapsed"] = time.monotonic() - start
            data = dict(metadata=meta, projection=stress, results=models)
            tag = "cpu_probe" if len(requested) > 1 else "cpu_probe_" + model
            dest = OUT / f"{tag}.json.gz"
            with gzip.open(dest, "wt", encoding="utf-8", compresslevel=5) as f:
                json.dump(data, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
            print(
                model,
                "done",
                round(records["wall"], 1),
                "s; max RSS MiB",
                round(records["max_rss_MiB"], 1),
                flush=True,
            )
        print(
            "output", dest.name, digest(dest.read_bytes()), "elapsed", round(meta["elapsed"], 1), flush=True
        )
        os.chdir(OUT)


if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ.update(TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        launch()
