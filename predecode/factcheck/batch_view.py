"""Render a self-contained viewer of the QNLI packet experiment."""

import csv
import gzip
import json
from pathlib import Path
from batch_common import digest

ROOT = Path("batch_results")
LABELS = {
    "u8_A": "U8 · исходный файл",
    "both_A": "Две выбранные проекции",
    "fp32_A": "FP32 · исходный файл",
    "first": "Только первая проекция",
    "second": "Только вторая проекция",
    "matched": "Две другие той же формы",
    "weight_selection": "Две по ошибке весов",
    "activation_only": "У выбранных двух вернули только входы",
    "weight_only": "У выбранных двух вернули только веса",
    "all": "Все 74 проекции",
}
KEYS = ("u8", "both", "fp32")


def rows(name):
    with (ROOT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def payload():
    for name, value in json.loads((ROOT / "files.json").read_text()).items():
        assert digest((ROOT / name).read_bytes()) == value
    with gzip.open(ROOT / "raw.json.gz", "rt", encoding="utf-8") as f:
        panel = json.load(f)
    with gzip.open(ROOT / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    host = panel["host"]
    codes = [x for x in ("avx2", "avx512f", "avx512_vnni", "avx_vnni") if x in host["flags"]]
    result = dict(
        cpu=host["cpu"],
        isa=", ".join(codes),
        version=host["versions"]["onnxruntime"],
        examples=[],
        modes={},
        results=[],
        projections=panel["choice"]["selected"],
    )
    metrics = {r["mode"]: r for r in rows("metrics.csv")}
    packets = {r["method"]: r for r in rows("packets.csv") if r["reference"].endswith("_B")}
    assert len(scores) == 1024
    for i, r in enumerate(scores):
        assert i // 64 == int(r["block"])
        result["examples"].append(
            dict(
                idx=int(r["idx"]),
                width=int(r["width"]),
                tokens=int(r["length"]),
                gold=int(r["positive"]),
                **{key: [float(r[key + "_" + s]) for s in ("A", "B")] for key in KEYS}
            )
        )
    for k in KEYS:
        t = packets[k + "_A"]
        counts = [int(metrics[k + "_" + s]["correct"]) for s in ("A", "B")]
        result["modes"][k] = dict(
            name=LABELS[k + "_A"],
            changed=int(t["changed"]),
            lo=float(t["lo975"]),
            hi=float(t["hi975"]),
            mae=float(t["mae"]),
            correct=counts,
        )
    for k, label in LABELS.items():
        t = metrics[k]
        result["results"].append(
            dict(
                name=label,
                correct=int(t["correct"]),
                flips=int(t["changed_vs_fp32"]),
                mae=float(t["mae_fp32"]),
                falsePositive=int(t["false_positive"]),
                falseNegative=int(t["false_negative"]),
                ms=float(t["cpu_ms"]),
                mb=int(t["size_bytes"]) / 1e6,
                layers=t["layers"].replace("all_74", "0–73"),
            )
        )
    return result


def compile_page(data, dest):
    template = Path("batch_view_template.html").read_text()
    assert template.count("/* DATA */") == 1
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    dest.write_text(template.replace("/* DATA */", packed), encoding="utf-8")


if __name__ == "__main__":
    compile_page(payload(), Path("batch_view.html"))
