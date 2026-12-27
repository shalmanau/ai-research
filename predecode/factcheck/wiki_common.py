"""Fixed WikiQA validation split and query-level policy, independent of labels."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def checksum(x):
    return digest(
        json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    )


def check_files(*manifests):
    for manifest in manifests:
        for line in Path(manifest).read_text().splitlines():
            sha, name = line.split()
            assert digest(Path(name).read_bytes()) == sha, name


FILES = json.loads(Path("multi_files.json").read_text())
VALIDATION = [
    FILES["tasks"]["wiki"]["file"][0].replace("/test-", "/validation-"),
    "7b774df06cb641feab1e7e3d01aa80eada5443b6a6c2807233d7837c2c50bc4e",
    263516,
]
MODELS = {"electra": FILES["models"]["qnli_electra"], "minilm": FILES["models"]["wiki_minilm"]}
MODES = ("u8", "pair", "minilm", "all")
QUESTION_COUNT = 296
CANDIDATE_COUNT = 2733
BUDGETS = (10, 25, 50, 75, 100)
BOOTSTRAP = 5000
SEED = 261229
OUTPUT = Path("wiki_results")


def fetch(spec):
    url, sha, n = spec
    assert url.startswith("https://huggingface.co/")
    for suffix in ("", "?download=true", ""):
        try:
            with urlopen(url + suffix, timeout=140) as f:
                blob = f.read(n + 1)
            if len(blob) == n and digest(blob) == sha:
                return blob
        except OSError:
            pass
    raise RuntimeError(f"unable to verify {url}")


def read_inputs(spec, fields):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    return (
        pq.ParquetFile(pa.BufferReader(fetch(spec))).read(columns=fields, use_threads=False).to_pylist()
    )


def groups(rows):
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r["question_id"], []).append(i)
    assert len(rows) == CANDIDATE_COUNT and len(by) == QUESTION_COUNT
    return list(by.values())


def ranking(grouped, logits):
    """For each question return the descending ranking and score of its first choice."""
    order = [sorted(candidates, key=lambda i: (-logits[i], i)) for candidates in grouped]
    priorities = sorted(range(len(order)), key=lambda i: (-logits[order[i][0]], grouped[i][0]))
    return order, priorities
