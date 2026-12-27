"""Assemble or verify a publication manifest without reading the raw cache."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote

MANIFEST = Path("PUBLIC.sha256")
FOLDERS = {
    "results",
    "listing_results",
    "listing_rule_results",
    "listing_review",
    "portability",
    "multi_results",
    "batch_results",
    "quant_results",
    "fixed_results",
    "wiki_results",
    "activation_results",
    "channel_results",
    "locate_results",
    "history",
    "models",
}
if Path("factor_results").is_dir():
    FOLDERS.add("factor_results")
EXTENSIONS = {
    ".py",
    ".js",
    ".md",
    ".html",
    ".sh",
    ".txt",
    ".sha256",
    ".json",
    ".jsonl",
    ".csv",
    ".gz",
    ".log",
}
FICTION = {"examples.jsonl", "listing_examples.jsonl"}
TABLES = {
    "source_text",
    "prompt",
    "response",
    "sentence",
    "question",
    "reference_summary",
    "article",
    "sentence1",
    "sentence2",
    "review_text",
    "summary_sentences",
    "address",
    "text",
    "passages",
}


def public_files():
    files = []
    for path in sorted(Path(".").iterdir()):
        if path == MANIFEST or path.name in (
            "cache",
            ".gitignore",
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
        ):
            continue
        if path.is_dir() and path.name not in FOLDERS:
            raise ValueError(f"Unknown directory {path}")
        for p in (sorted(path.rglob("*")) if path.is_dir() else [path]):
            if p.is_symlink() or p.is_absolute() or "cache" in p.parts:
                raise ValueError(f"Unexpected path {p}")
            if not p.is_file():
                continue
            if p.suffix not in EXTENSIONS or p.name.startswith("."):
                raise ValueError(f"Unexpected extension {p}")
            if p.suffix == ".jsonl" and str(p) not in FICTION:
                raise ValueError(f"Non-fiction JSON lines {p}")
            files.append(str(p))
    return sorted(files)


def checksum(name):
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def inspect_table(path):
    compressed = path.name.endswith(".tsv.gz")
    with gzip.open(path, "rt", encoding="utf-8") if compressed else path.open(encoding="utf-8") as f:
        rows = csv.reader(f, delimiter="\t" if compressed else ",")
        heading = next(rows)
        if TABLES.intersection(heading):
            raise ValueError(f"Source text fields in {path}")
        for r in rows:
            if len(r) != len(heading) or any(len(cell) > 160 or "\n" in cell for cell in r):
                raise ValueError(f"Review unexpected table cell in {path}")


def inspect_probe(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        obj = json.load(f)
    if set(obj) != {"metadata", "projection", "results"}:
        raise ValueError(f"Unexpected diagnostic sections in {path}")
    if not set(obj["metadata"]["host"]) <= {"model", "flags", "machine"}:
        raise ValueError(f"Unexpected host metadata in {path}")
    for m in obj["results"].values():
        for opt in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
            for name, rows in m[opt].items():
                if name == "profile":
                    continue
                for r in rows:
                    if not (
                        len(r) == 5
                        and isinstance(r[0], int)
                        and re.fullmatch("[a-f0-9]{64}", r[1])
                        and all(isinstance(z, (int, float)) for z in r[2:])
                    ):
                        raise ValueError(f"Unexpected diagnostic row in {path}")


def inspect_panel(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    if set(d) != {"mode", "workers", "selected", "elapsed", "hashes", "models"}:
        raise ValueError(f"Unexpected panel contents in {path}")
    for obj in d["models"].values():
        if "error" in obj:
            assert set(obj) == {"error", "wall"}
            continue
        assert set(obj) == {"metadata", "results", "projection"}
        meta = obj["metadata"]
        assert set(meta["host"]) == {"machine", "model", "flags"}
        inputs = meta["inputs"]
        assert set(inputs) == {
            "n",
            "n_groups",
            "n_truncated",
            "input_order_sha256",
            "tokens_types_sha256",
            "offsets_sha256",
            "lengths",
            "pad",
            "batch_size",
            "order",
        }
        assert all(isinstance(i, int) and re.fullmatch("[a-f0-9]{64}", g) for i, g in inputs["order"])
        for trial in obj["results"].values():
            parts = [trial] + ([trial["short"]] if "short" in trial else [])
            for part in parts:
                assert all(isinstance(i, int) for i in part["ids"])
                assert all(all(isinstance(x, (int, float)) for x in v) for v in part["values"])


def inspect_batch(path, activation=False):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    metadata = "groups" if activation else "projections"
    if set(d) != {"workers", "timing", "wall_seconds", "host", "cal", "test", "choice", metadata}:
        raise ValueError(f"Unexpected batch contents in {path}")
    assert set(d["host"]) == {
        "cpu",
        "flags",
        "machine",
        "python",
        "versions",
        "ort_build",
        "execution",
        "hashes",
    }
    if activation:
        assert all(set(g) == {"index", "category", "signature", "products"} for g in d["groups"])
        assert all(re.fullmatch(r"/[a-zA-Z0-9._/]+_quant", p) for g in d["groups"] for p in g["products"])
        assert set(d["choice"]) == {
            "order",
            "selected",
            "matched",
            "sensitivity",
            "baseline",
            "shift",
            "shift_distances",
            "oracle",
            "oracle_distances",
        }
        assert all(set(r) == {"within", "across", "ratio"} for r in d["choice"]["sensitivity"])
        extras = {"graph_cpu", "timing", "before_MiB", "warm_MiB", "live_MiB"}
    else:
        assert all(
            set(p)
            == {"index", "name", "weight", "shape", "weight_relative_error", "max_quantization_units"}
            for p in d["projections"]
        )
        assert set(d["choice"]) == {
            "order",
            "selected",
            "matched",
            "weight",
            "baseline_mae",
            "projection_mae",
        }
        extras = {"intervention", "schedule", "run_cpu", "run_wall"}
    for section, n in (("cal", 128 if activation else 64), ("test", 1024)):
        stage = d[section]
        assert set(stage) == {"rows", "layouts", "results", "workers"}
        assert all(set(w) == {"elapsed", "peak_MiB"} for w in stage["workers"])
        rows = stage["rows"]
        assert set(rows) == {"ids", "lengths", "n_truncated", "data_sha256", "tokens_sha256"}
        for key in ("ids", "lengths"):
            assert len(rows[key]) == n and all(isinstance(v, int) for v in rows[key])
        assert all(re.fullmatch("[a-f0-9]{64}", rows[k]) for k in ("data_sha256", "tokens_sha256"))
        for layout in stage["layouts"].values():
            assert set(layout) == {
                "feed_sha256",
                "rows_sha256",
                "batch_layout_sha256",
                "widths",
                "n_batches",
            }
            assert all(re.fullmatch("[a-f0-9]{64}", v) for k, v in layout.items() if k.endswith("sha256"))
            assert all(isinstance(v, int) for v in layout["widths"])
        for result in stage["results"].values():
            assert set(result) == extras | {
                "model_sha256",
                "bytes",
                "indices",
                "values",
                "profile",
                "create_cpu",
                "repeat_max",
            }
            assert set(result["profile"]) == {"ops", "order"}
            assert all(isinstance(v, int) for v in result["profile"]["ops"].values())
            assert len(result["values"]) == n * (2 if activation else 1)
            assert all(math.isfinite(v) for v in result["values"])


def inspect_fixed(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    assert set(d) == {
        "host",
        "rows",
        "layout",
        "profiles",
        "groups",
        "packets",
        "row_indices",
        "elapsed",
        "peak_MiB",
        "restricted",
    }
    assert set(d["host"]) == {
        "cpu",
        "flags",
        "machine",
        "python",
        "versions",
        "ort_build",
        "execution",
        "hashes",
    }
    assert set(d["rows"]) == {"ids", "lengths", "n_truncated", "data_sha256", "tokens_sha256"}
    assert set(d["layout"]) == {
        "feed_sha256",
        "rows_sha256",
        "batch_layout_sha256",
        "widths",
        "n_batches",
    }
    assert all(
        isinstance(v, int)
        for seq in (d["rows"]["ids"], d["rows"]["lengths"], d["packets"], d["row_indices"])
        for v in seq
    )
    assert set(d["profiles"]) == {"u8", "pair"}
    for r in d["profiles"].values():
        assert set(r) == {"model_sha256", "bytes", "create_cpu", "values", "run_cpu", "repeat_max"}
        assert len(r["values"]) == len(d["row_indices"]) and all(math.isfinite(x) for x in r["values"])
    assert all(set(g) == {"index", "category", "signature", "products"} for g in d["groups"])


def inspect_wiki(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    assert set(d) == {"common", "trials", "modes"}
    info = d["common"]
    assert set(info) == {"groups", "input_sha256", "validation_sha256", "overlap", "host"}
    assert len(info["groups"]) == 296 and sorted(i for group in info["groups"] for i in group) == list(
        range(2733)
    )
    assert set(info["host"]) == {
        "cpu",
        "flags",
        "machine",
        "python",
        "versions",
        "ort_build",
        "execution",
        "hashes",
        "wiki_sha256",
    }
    assert set(info["overlap"]) == {"unique_questions", "unique_answers", "wiki", "qnli"}
    assert all(set(info["overlap"][t]) == {"questions", "answers"} for t in ("wiki", "qnli"))
    assert set(d["modes"]) == set(d["trials"]) <= {"u8", "pair", "all", "minilm"}
    for mode, trial in d["trials"].items():
        assert set(trial) == {"inputs", "profile", "source_sha256"}
        assert set(trial["inputs"]) == {"offsets_sha256", "packets_sha256", "truncated", "n_batches"}
        profile = trial["profile"]
        assert set(profile) == {
            "mode",
            "model_sha256",
            "bytes",
            "logits",
            "create_cpu",
            "run_cpu",
            "wall",
            "peak_MiB",
            "repeat_delta",
        }
        assert len(profile["logits"]) == 2733 and all(math.isfinite(x) for x in profile["logits"])
        assert profile["mode"] == mode


def inspect(paths):
    names = set(paths)
    if any(not any(name.startswith(dir_name + "/") for name in paths) for dir_name in FOLDERS):
        raise ValueError("Incomplete publication bundle")
    for item in paths:
        p = Path(item)
        if p.suffix == ".csv" or p.name.endswith(".tsv.gz"):
            inspect_table(p)
        elif p.name.endswith(".json.gz") and p.parent.name == "portability":
            inspect_probe(p)
        elif item == "multi_results/raw.json.gz":
            inspect_panel(p)
        elif item == "batch_results/raw.json.gz":
            inspect_batch(p)
        elif item == "quant_results/raw.json.gz":
            inspect_batch(p, activation=True)
        elif item == "fixed_results/raw.json.gz":
            inspect_fixed(p)
        elif item == "wiki_results/raw.json.gz":
            inspect_wiki(p)
        elif item in {
            "wiki_results/u8.json.gz",
            "wiki_results/pair.json.gz",
            "wiki_results/minilm.json.gz",
        }:
            combined = json.loads(gzip.decompress((p.parent / "raw.json.gz").read_bytes()))
            record = json.loads(gzip.decompress(p.read_bytes()))
            key = p.name.split(".")[0]
            assert record.pop("common") == combined["common"]
            assert dict(record, source_sha256=checksum(item)) == combined["trials"][key]
        elif item == "factor_results/raw.json.gz":
            from factor_report import inspect as inspect_factor, read as read_factor

            assert inspect_factor(read_factor(p))
        elif item == "channel_results/raw.json.gz":
            from channel_report import inspect as inspect_channels, read as read_channels

            assert inspect_channels(read_channels(p))
        elif item == "activation_results/raw.json.gz":
            from activation_report import check, read

            assert check(read(p))
        elif p.suffix == ".gz" and item != "models/term_df.bin.gz":
            raise ValueError(f"Unknown compressed payload {item}")
        elif p.suffix == ".md":
            for ref in re.findall(r"\]\(([^)]+)\)", p.read_text()):
                if ref.startswith(("https://", "http://", "#")):
                    continue
                target = (p.parent / unquote(ref.split("#")[0])).resolve().relative_to(Path.cwd())
                if str(target) not in names and target != MANIFEST and not target.is_dir():
                    raise ValueError(f"Missing linked file {ref} in {item}")
        elif p.suffix == ".html":
            html = p.read_text()
            if re.search(r"<script[^>]+\bsrc\s*=|<iframe\b|\bfetch\(", html, re.I):
                raise ValueError(f"Unexpected external dependency in {item}")
    print("Inspected", len(paths), "files,", sum(Path(x).stat().st_size for x in paths), "bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="release preparation only, replace the manifest"
    )
    args = parser.parse_args()
    if args.write:
        paths = public_files()
        inspect(paths)
        MANIFEST.write_text("".join(f"{checksum(name)}  {name}\n" for name in paths))
    else:
        entries = [line.split("  ", 1) for line in MANIFEST.read_text().splitlines()]
        for digest, name in entries:
            p = Path(name)
            if (
                p.is_absolute()
                or ".." in p.parts
                or "cache" in p.parts
                or p.is_symlink()
                or checksum(name) != digest
            ):
                raise ValueError(f"Invalid file {name}")
        inspect([name for _, name in entries])
    print("Manifest SHA-256", checksum(MANIFEST))


if __name__ == "__main__":
    main()
