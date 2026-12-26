"""Offline ONNX CPU arithmetic check. No models, documents or network.

Exit 0 = exact on all supplied cases, 1 = signed-only clipping pattern,
2 = another mismatch. A clean result never replaces a model-level test.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import base64
from collections import Counter
import hashlib
import platform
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


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checksum(x):
    return digest(json.dumps(x, ensure_ascii=True, separators=(",", ":"), sort_keys=True).encode())


def cpu_meta():
    src = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
    fields = {
        line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip()
        for line in src.splitlines()
        if ":" in line
    }
    isa = [f for f in fields.get("flags", "").split() if f.startswith(("avx", "sse", "amx", "fma", "xsave"))]
    return {"machine": platform.machine(), "model": fields.get("model name", "unknown"), "flags": isa}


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


def verdict(projections):
    assert len(projections) == 8
    for key, row in projections.items():
        assert row["total"] == 1024 and 0 < row["sensitive"] < row["total"]
        assert row["profile"]["executed_providers"] == ["CPUExecutionProvider"]
    if not any(row["exact_mismatch"] for row in projections.values()):
        return 0
    affected = [(k, row) for k, row in projections.items() if row["exact_mismatch"]]
    if all(
        key.startswith("s8_")
        and row["safe_mismatch"] == 0
        and row["saturated_matches"] == row["exact_mismatch"]
        for key, row in affected
    ):
        return 1
    return 2


def precision_session(blob, level):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    cfg.inter_op_num_threads = 1
    cfg.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    cfg.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)
    cfg.add_session_config_entry("session.x64quantprecision", "1")
    cfg.add_session_config_entry("session.intra_op.allow_spinning", "0")
    cfg.add_session_config_entry("session.inter_op.allow_spinning", "0")
    cfg.enable_profiling = True
    cfg.profile_file_prefix = str(Path.cwd() / ("graph_" + str(time.time_ns())))
    return ort.InferenceSession(blob, sess_options=cfg, providers=["CPUExecutionProvider"])


def check():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import onnxruntime as ort

    original = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="arithmetic_") as folder:
        try:
            os.chdir(folder)
            projections = stress_test()
            with patch(__name__ + ".open_session", new=precision_session):
                control = stress_test()
        finally:
            os.chdir(original)
    result = verdict(projections)
    return dict(
        status=result,
        onnxruntime=ort.__version__,
        cpu=cpu_meta(),
        projections=projections,
        precision_control=control,
        message=[
            "На приведённых примерах все результаты точны. Отдельно проверьте решения вашей модели.",
            "В знаковом варианте есть расхождения, совпадающие с насыщением 16-битных сумм. "
            "Проверьте модель на репрезентативных примерах с FP32 и U8U8 до переноса.",
            "Есть расхождения с эталоном. Проверьте конфигурацию и вычисления до переноса модели.",
        ][result],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the complete diagnostic record")
    args = parser.parse_args()
    data = check()
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print(data["cpu"]["model"], "· ONNX Runtime", data["onnxruntime"])
        print("Количество расхождений до и после session.x64quantprecision=1")
        for key, r in sorted(data["projections"].items()):
            alt = data["precision_control"][key]
            print(f"{key:32s} {r['exact_mismatch']:>4d} → {alt['exact_mismatch']:>4d} из {r['total']}")
        print(data["message"])
    raise SystemExit(data["status"])
