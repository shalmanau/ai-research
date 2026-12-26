"""Historical diagnostic of two training anchors only. Never imports held-out model results."""

from pathlib import Path
import gzip
import json
import math
from blind_worker import sha, fingerprint, TINY_COLS, NLI_COLS
from extract import selection, path

HISTORY = Path("history/padding_v1")
CACHE = Path("cache")


def read_dev(folder):
    meta = json.loads((folder / "factcheck_manifest.json").read_text())
    obj = folder / "factcheck_blind.jsonl.gz"
    assert sha(obj) == meta["score_hash"] and obj.stat().st_size == meta["bytes"]
    assert meta["idf_hash"] == sha(CACHE / "idf.json")
    for f, h in meta["source_hashes"].items():
        assert h == sha(HISTORY / f if f == "nli.py" else f)
    with gzip.open(obj, "rt", encoding="utf-8") as stream:
        out = {}
        for line in stream:
            # Never retain a test prediction. Split appears at the start of the serialized row.
            if not line.startswith('{"split":"dev",'):
                continue
            r = json.loads(line)
            assert r["split"] == "dev"
            out[r["phase"], r["source"]] = r
    assert len(out) == 4
    return out


def delta(a, b):
    v = [abs(x - y) for x, y in zip(a, b, strict=True)]
    assert all(map(math.isfinite, v))
    return dict(n=len(v), mean_abs=sum(v) / len(v), max_abs=max(v), above_002=sum(x > 0.02 for x in v))


def report():
    remote = read_dev(CACHE / "kaggle_result")
    smoke = read_dev(CACHE / "remote_smoke")
    records = {}
    a, b, c, d = [], [], [], []
    ta, tb, tc = [], [], []
    for x in selection("dev", 1):
        key = x["source"]
        for run in (remote, smoke):
            for model in ("tiny", "nli"):
                assert run[model, key]["signature"] == fingerprint(x)
        records[key] = dict(task=x["task"], input_sha256=fingerprint(x))

        def rows(p):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)

        old = rows(CACHE / "padding_v1" / "nli_dev" / (key + ".json.gz"))
        fresh = rows(path("nli", "dev", key))
        for (u, p), (v, q), r, s in zip(
            old, fresh, remote["nli", key]["scores"], smoke["nli", key]["scores"], strict=True
        ):
            assert u["uid"] == v["uid"] == r[0] == s[0]
            a.extend(p[k] for k in NLI_COLS)
            b.extend(r[2:])
            c.extend(s[2:])
            d.extend(q[k] for k in NLI_COLS)
        t = rows(path("tiny", "dev", key))
        for local, r, s in zip(t, remote["tiny", key]["scores"], smoke["tiny", key]["scores"], strict=True):
            assert local["uid"] == r[0] == s[0]
            ta.extend(local[k] for k in TINY_COLS[:3])
            tb.extend(r[1:4])
            tc.extend(s[1:4])
    assert len(a) == 518 and len(ta) == 222
    return dict(
        anchors=records,
        invalid_nli_local_vs_packaged_local=delta(a, c),
        invalid_nli_local_vs_packaged_remote=delta(a, b),
        invalid_vs_corrected_preprocessing_local=delta(a, d),
        tiny_local_vs_packaged_local=delta(ta, tc),
        tiny_local_vs_packaged_remote=delta(ta, tb),
    )


if __name__ == "__main__":
    data = report()
    print(data)
    (HISTORY / "anchor_check.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
