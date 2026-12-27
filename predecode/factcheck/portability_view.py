"""Embed de-identified paired scores in a self-contained HTML comparison."""

import csv
import gzip
import json
import math
from pathlib import Path

OUT = Path("portability")


def table(filename):
    with (OUT / filename).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def host(source):
    with gzip.open(OUT / (source + ".json.gz"), "rt", encoding="utf-8") as f:
        meta = json.load(f)["metadata"]
    cpu = meta["host"]
    isa = [k for k in ("avx2", "avx512f", "avx512_vnni", "avx_vnni") if k in cpu["flags"]]
    return " · ".join([cpu["model"], ", ".join(isa), "ORT " + meta["versions"]["onnxruntime"]])


def values(model):
    extra = model == "precision"
    key = "" if extra else "_" + model
    prefix = "precision_" if extra else ""
    rows = []
    for r in table(prefix + "per_pair.csv"):
        x = [int(r["idx"]), int(r["gold_entailment"])]
        for h in ("local", "remote"):
            x.extend([float(r[h + key + "_p"]), int(r[h + key + "_entails"])])
        assert all(0 <= z <= 1 and math.isfinite(z) for z in x[1:])
        rows.append(x)
    assert len(rows) == len({r[0] for r in rows}) == 277
    source = next(
        r
        for r in table(prefix + "between_hosts.csv")
        if r["condition"] == "batched" and (extra or r["model"] == model)
    )
    count = sum(r[3] != r[5] for r in rows)
    distance = sum(abs(r[2] - r[4]) for r in rows) / len(rows)
    assert count == int(source["flips"])
    assert math.isclose(distance, float(source["p_mae"]), abs_tol=1e-12)
    return dict(
        pairs=sorted(rows),
        flip_ci=[float(source["flip_" + k]) for k in ("lo", "hi")],
        mae_ci=[float(source["p_mae_" + k]) for k in ("lo", "hi")],
        flipped=count,
    )


def main():
    variants = {v: values(v) for v in ("s8", "precision", "u8", "fp32")}
    assert len({tuple(tuple(x[:2]) for x in v["pairs"]) for v in variants.values()}) == 1
    data = dict(hosts=[host(h) for h in ("local", "remote")], variants=variants)
    template = Path("portability_view_template.html").read_text()
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    assert template.count("/*RESULTS*/") == 1
    Path("portability_view.html").write_text(template.replace("/*RESULTS*/", packed))
    print("Portability comparison written for", len(variants), "conditions")


if __name__ == "__main__":
    main()
