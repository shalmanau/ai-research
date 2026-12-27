"""Reproduce the two label-free screens with the preselected U8 model."""

import gc
import gzip
import json
from pathlib import Path
import resource
from batch_common import digest, TASK, checksum
from batch_engine import fetch
from quant_common import reserve, encode_rows
from locate_u8 import fiction, measure
import pyarrow as pa
import pyarrow.parquet as pq

DEST = Path("cache/locate")


def choose(tok):
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    records = (
        pq.ParquetFile(pa.BufferReader(fetch("dataset", False)))
        .read(columns=TASK["fields"], use_threads=False)
        .to_pylist()
    )
    assert TASK["fields"] == ["idx", "question", "sentence"]
    pool = reserve(records)["cal"]
    used = set(encode_rows(records, tok, "cal")[1]["ids"])
    # The 64 shortest unused entries formed the independent activation diagnostic in J.
    previous = json.loads(gzip.decompress(Path("cache/activation/measurement.json.gz").read_bytes()))
    used.update(previous["rows"]["ids"])
    candidates = [r for r in pool if r["idx"] not in used]
    assert len(candidates) == 62
    ranking = sorted(candidates, key=lambda r: digest(f'locate|qnli|{r["idx"]}'.encode()))
    selected = ranking[:32]
    return [r["idx"] for r in selected], [(r["question"], r["sentence"]) for r in selected]


def run():
    assert __debug__
    for path in ("locate_code.sha256", "locate_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, name = line.split()
            assert sha == digest(Path(name).read_bytes())
    original = fetch("u8", False)
    tok = fetch("tokenizer", False)
    ids, qnli = choose(tok)
    outputs = {}
    for name, pairs in (("fiction", fiction()), ("qnli", qnli)):
        print("Checking", name, len(pairs), "pairs", flush=True)
        outputs[name] = dict(input_sha256=checksum(pairs), results=measure(original, tok, pairs))
        gc.collect()
    output = dict(
        ids=ids, checks=outputs, peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    )
    DEST.mkdir(parents=True, exist_ok=True)
    file = DEST / "probe.json"
    file.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print("Completed", digest(file.read_bytes()), flush=True)


if __name__ == "__main__":
    run()
