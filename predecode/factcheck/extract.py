"""Resumable model scoring. Each complete source saved as one gzip member."""

import argparse
import gzip
import json
from itertools import chain
from pathlib import Path
import resource
import time
from corpus import CACHE, get, hid


def selection(split, n=None):
    records = sorted(get(f"{split}.jsonl"), key=lambda x: hid(x["source"]))
    tasks = sorted({x["task"] for x in records})
    by_task = [[x for x in records if x["task"] == task][:n] for task in tasks]
    for i in range(max(map(len, by_task))):
        for group in by_task:
            if i < len(group):
                yield group[i]


def path(kind, split, source):
    return CACHE / "extract" / f"{kind}_{split}" / f"{source}.json.gz"


def load(kind, split, n=None):
    for x in selection(split, n):
        dest = path(kind, split, x["source"])
        with gzip.open(dest, "rt", encoding="utf-8") as f:
            yield from json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["nli", "tiny", "lex"])
    parser.add_argument("split", nargs="+", help="split, optionally :sources_per_task")
    args = parser.parse_args()
    if args.kind == "nli":
        from nli import NLI
        from features import extract_source

        model = NLI()
    elif args.kind == "tiny":
        from tiny import Tiny, extract_source

        model = Tiny()
    else:
        from features import extract_source
        import numpy as np

        model = lambda pairs: np.zeros((len(pairs), 3))
    for arg in args.split:
        split, _, n = arg.partition(":")
        n = int(n) if n else None
        rows = list(selection(split, n))
        start = time.monotonic()
        n_done = sents = 0
        for i, x in enumerate(rows):
            dest = path(args.kind, split, x["source"])
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0, c0 = time.monotonic(), time.process_time()
            out = extract_source(x, model)
            tmp = dest.with_suffix(".tmp")
            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=2) as f:
                json.dump(out, f, separators=(",", ":"))
            if split.endswith("test"):
                profile = dict(
                    cpu=time.process_time() - c0,
                    wall=time.monotonic() - t0,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    answers=len(x["answers"]),
                    sentences=len(out),
                )
                if args.kind == "nli":
                    profile.update(nli_pairs=model.last_pairs, nli_truncated=model.last_truncated)
                dest.with_suffix(".timing").write_text(json.dumps(profile))
            tmp.replace(dest)
            n_done += 1
            sents += len(out)
            if n_done <= 4 or n_done % 10 == 0 or i == len(rows) - 1:
                secs = time.monotonic() - start
                print(
                    f"{args.kind} {split} {i+1}/{len(rows)}, {sents} new sentences in {secs:.1f}s ({secs/sents:.4f}s/sent), peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024} MB"
                )


if __name__ == "__main__":
    main()
