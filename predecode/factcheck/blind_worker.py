"""Generate unlabeled model signals. Inputs are never copied into output files."""

import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

from corpus import CACHE, get, hid

NLI_COLS = ["nli_top_e", "nli_top_c", "nli_max_e", "nli_max_c", "nli_mean_e", "nli_mean_c", "nli_max_margin"]
TINY_COLS = ["tiny_max", "tiny_top3", "tiny_mean", "tiny_a", "tiny_b", "tiny_input"]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fingerprint(x):
    # Identical on public annotation-free records and local labeled records.
    answers = [[a["id"], a["text"], [s[:2] for s in a["spans"]]] for a in x["answers"]]
    data = [x["source"], x["task"], x["question"], x["passages"], answers]
    return hashlib.sha256(json.dumps(data, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def blind_sources(smoke=False):
    items = []
    dev = list(get("dev.jsonl"))
    for task in ("QA", "Summary"):
        x = min((r for r in dev if r["task"] == task), key=lambda r: hid(r["source"]))
        items.append(("dev", x))
    if not smoke:
        for split in ("ragtest", "franktest"):
            items.extend((split, x) for x in get(split + ".jsonl"))
    return sorted(items, key=lambda r: hid(r[1]["source"]))


def infer(phase, ix, total, smoke=False):
    if phase == "nli":
        from nli import NLI
        from features import extract_source

        model = NLI()
    else:
        from tiny import Tiny, extract_source

        model = Tiny()
        if os.environ.get("FACTCHECK_TINY_GPU") == "1":
            import torch

            gpu_device = torch.device("cuda", ix % torch.cuda.device_count())
            model.model.to(gpu_device)
    records = blind_sources(smoke)[ix::total]
    dest = CACHE / f"{phase}_{ix}.jsonl.gz"
    t = time.monotonic()
    with gzip.open(dest, "wt", encoding="utf-8", compresslevel=3) as f:
        for i, (split, x) in enumerate(records):
            assert all(s[2:] == [None, None, None] for a in x["answers"] for s in a["spans"])
            t0, c0 = time.monotonic(), time.process_time()
            out = extract_source(x, model)
            if phase == "nli":
                scores = [[m["uid"], m["nli_witness"], *[v[k] for k in NLI_COLS]] for m, v in out]
            else:
                scores = [[v["uid"], *[v[k] for k in TINY_COLS]] for v in out]
            profile = dict(
                cpu=time.process_time() - c0,
                wall=time.monotonic() - t0,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                answers=len(x["answers"]),
                sentences=len(out),
            )
            if phase == "nli":
                profile.update(nli_pairs=model.last_pairs, nli_truncated=model.last_truncated)
            row = dict(
                split=split,
                source=x["source"],
                phase=phase,
                signature=fingerprint(x),
                profile=profile,
                scores=scores,
            )
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=f)
            if (i + 1) % 25 == 0 or i + 1 == len(records):
                print(
                    f"{phase}, worker {ix+1}: {i+1}/{len(records)} ({time.monotonic()-t:.1f} s)", flush=True
                )


if __name__ == "__main__":
    infer(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] == "smoke")
