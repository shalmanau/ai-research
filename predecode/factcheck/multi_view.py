"""Compose a self-contained panel from approved numeric summaries."""

import csv
import gzip
import json
from pathlib import Path
import math
from cpu_multi import digest
from rte_agreement import data as rte_data

OUT = Path("multi_results")
LABELS = {
    "qnli_electra": ("ELECTRA Base", "QNLI · отвечает ли фраза на вопрос"),
    "rte_deberta": ("DeBERTa V3 Small", "RTE · следует ли утверждение из текста"),
    "mrpc_roberta": ("RoBERTa Base", "MRPC · эквивалентны ли сообщения"),
    "sst_distilbert": ("DistilBERT", "SST-2 · положительна ли тональность"),
    "wiki_minilm": ("MiniLM L6", "WikiQA · выбор ответа на вопрос"),
    "wiki_tinybert": ("TinyBERT L2", "WikiQA · выбор ответа на вопрос"),
}
MODES = ("s8", "precision", "u8", "fp32")


def rows(name):
    with (OUT / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def payload():
    for name, value in json.loads((OUT / "files.json").read_text()).items():
        assert digest((OUT / name).read_bytes()) == value
    with gzip.open(OUT / "raw.json.gz", "rt", encoding="utf-8") as f:
        panel = json.load(f)
    available = [k for k in LABELS if "error" not in panel["models"][k]]
    meta = panel["models"][available[0]]["metadata"]
    host = meta["host"]
    isa = [k for k in ("avx2", "avx512f", "avx512_vnni", "avx_vnni") if k in host["flags"]]
    result = dict(cpu=host["model"], isa=", ".join(isa), version=meta["versions"]["onnxruntime"], models=[])
    result["rte"] = {r["mode"]: r for r in rte_data()}
    metrics = {
        (r["model"], r["mode"]): r
        for filename in ("classification.csv", "ranking.csv")
        if (OUT / filename).is_file()
        for r in rows(filename)
    }
    short = {
        r["model"]: r for r in rows("label_free.csv") if r["method"] == "s8" and r["reference"] == "precision"
    }
    times = {(r["model"], r["mode"]): r for r in rows("timing.csv")}
    diff = {
        r["model"]: r
        for r in rows("quality_differences.csv")
        if r["metric"] in ("accuracy", "top1") and r["method"] == "precision" and r["reference"] == "s8"
    }
    for key in available:
        name, desc = LABELS[key]
        ranking = key.startswith("wiki_")
        d = diff[key]
        s = short[key]
        cpu = sum(float(times[key, m]["probe_cpu"]) for m in ("s8", "precision"))
        create = sum(float(times[key, m]["create_cpu"]) for m in ("s8", "precision"))
        item = dict(
            key=key,
            name=name,
            desc=desc,
            ranking=ranking,
            modes={},
            n=int(s["units"]),
            probe=dict(
                flips=int(s["rebatched_flips"]),
                alert=s["rebatched_alert"] == "True",
                mae=None if ranking else float(s["rebatched_mae"]),
                other_flips=int(s["other_flips"]),
                other_n=int(s["other_n"]),
                other_alert=s["other_alert"] == "True",
                probe_cpu=cpu,
                create_cpu=create,
                rows=int(times[key, "s8"]["probe_n"]),
            ),
            gain=dict(
                delta=float(d["delta"]),
                gained=int(d["gained"]),
                lost=int(d["lost"]),
                n=int(d["n"]),
                lo=float(d["lo95"]),
                hi=float(d["hi95"]),
            ),
        )
        assert item["n"] - item["probe"]["other_n"] == 32
        for mode in MODES:
            r = metrics[key, mode]
            n = int(r["n"])
            assert n == item["n"]
            hit = int(r["relevant_top1"] if ranking else r["correct"])
            eligible = int(r["eligible"]) if ranking else n
            assert eligible == item["gain"]["n"]
            item["modes"][mode] = dict(
                changed=int(r["changed_vs_fp32"]),
                correct=hit,
                mae=None if ranking else float(r["mae_fp32"]),
                cpu_ms=float(times[key, mode]["cpu_ms_per_row"]),
            )
        a, b = item["modes"]["s8"], item["modes"]["precision"]
        assert math.isclose(
            (b["correct"] - a["correct"]) / item["gain"]["n"], item["gain"]["delta"], abs_tol=1.0e-10
        )
        result["models"].append(item)
    return result


def page(data):
    template = Path("multi_view_template.html").read_text()
    assert template.count("/*PANEL*/") == 1
    packed = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("/*PANEL*/", packed)


if __name__ == "__main__":
    data = payload()
    Path("multi_view.html").write_text(page(data))
    print("Wrote CPU panel for", len(data["models"]), "models.")
