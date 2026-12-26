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

from cpu_probe import cpu_meta, stress_test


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

    root = Path(__file__).resolve().parent
    original = Path.cwd()
    tmp = root / "cache" / "tmp"
    tmp.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=tmp, prefix="arithmetic_") as folder:
        try:
            os.chdir(folder)
            projections = stress_test()
            with patch("cpu_probe.open_session", new=precision_session):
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
