"""Generate an offline, per-pair comparison of fixed ELECTRA U8 conversions."""

from pathlib import Path
import csv
import gzip
import json
from batch_common import digest

FILES = Path("channel_results")


def payload():
    for name, expected in json.loads((FILES / "files.json").read_text()).items():
        assert digest((FILES / name).read_bytes()) == expected
    methods = ["u8", "one", "pair", "control", "eight"]
    with gzip.open(FILES / "scores.tsv.gz", "rt", encoding="utf-8") as f:
        scores = list(csv.DictReader(f, delimiter="\t"))
    with (FILES / "metrics.csv").open() as f:
        metrics = {r["mode"]: r for r in csv.DictReader(f)}
    with Path("channel_thresholds.csv").open() as f:
        threshold = list(csv.DictReader(f))
    with gzip.open("quant_results/labels.tsv.gz", "rt", encoding="utf-8") as f:
        reference = list(csv.DictReader(f, delimiter="\t"))
    assert [r["idx"] for r in scores] == [r["idx"] for r in reference]
    assert len(scores) == 1024 and all(int(row["block"]) == i // 64 for i, row in enumerate(scores))
    choices = json.loads((FILES / "selection.json").read_text())["choices"]
    maxima = {}
    with (FILES / "maxima.csv").open() as f:
        for r in csv.DictReader(f):
            if int(r["rank"]) <= 2:
                maxima.setdefault(r["group"], []).append([int(r["channel"]), float(r["max_abs"])])
    rows = [[int(r["idx"]), int(r["positive"]), *[float(r[m]) for m in methods]] for r in scores]
    data = dict(
        methods=methods,
        rows=rows,
        choices=choices,
        maxima=maxima,
        added=[int(metrics[m]["added_bytes"]) for m in methods],
        fixed={
            m: [int(metrics[m][k]) for k in ("correct", "false_positive", "false_negative")]
            for m in methods
        },
        transfer=[
            {
                k: r[k]
                for k in (
                    "policy",
                    "mode",
                    "correct",
                    "false_positive",
                    "false_negative",
                    "new_errors",
                    "new_false_positive",
                    "fixed",
                )
            }
            for r in threshold
            if r["reference"] == "u8"
        ],
        cutoffs=json.loads(Path("fixed_thresholds.json").read_text())["cutoffs"],
    )
    return data


if __name__ == "__main__":
    template = Path("channel_view_template.html").read_text()
    assert template.count("/* DATA */") == 1
    packed = json.dumps(payload(), separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
    html = template.replace("/* DATA */", packed)
    Path("channel_view.html").write_text(html)
    print("Wrote channel_view.html", len(html.encode()), "bytes")
