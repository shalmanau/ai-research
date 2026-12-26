"""Public business descriptions. No original text is written to analysis outputs."""

from collections import defaultdict
from corpus import get, hid, words, rag_spans, segment


def data(split, blind=True):
    assert split in ("train", "test")
    src = {r["source_id"]: r for r in get("rag/source_info.jsonl") if r["task_type"] == "Data2txt"}
    responses = defaultdict(list)
    test_keys = set()
    keys = {}
    for k, rec in src.items():
        info = rec["source_info"]
        keys[k] = " ".join(words(" ".join(str(info.get(q) or "") for q in ["name", "address", "city"])))
    for r in get("rag/response.jsonl", blind=blind):
        k = r["source_id"]
        if k not in src or r["quality"] != "good" or not r["response"].strip():
            continue
        if r["split"] == "test":
            test_keys.add(keys[k])
        if r["split"] == split:
            responses[k].append(r)
    for k, answers in responses.items():
        if split == "train" and keys[k] in test_keys:
            continue
        yield k, src[k], answers


def spans_for(row, blind):
    if blind:
        return [[a, b, None, None, None] for a, b in segment(row["response"])]
    return rag_spans(row)


def tiny_test():
    from pathlib import Path
    from tiny import Tiny
    import time, json, resource, gzip

    dest = Path("cache/listing_tiny.jsonl.gz")
    model = Tiny()
    seen = 0
    start = time.monotonic()
    t = time.process_time()
    with gzip.open(dest.with_suffix(".tmp"), "wt", encoding="utf-8") as f:
        for i, (k, src, rows) in enumerate(data("test", blind=True)):
            for row in rows:
                assert "labels" not in row
                spans = spans_for(row, True)
                offsets, p, total = model(src["prompt"], row["response"])
                for j, (a, b, *_) in enumerate(spans):
                    z = p[(offsets[:, 0] < b) & (a < offsets[:, 1])]
                    if not len(z):
                        raise ValueError((row["id"], j))
                    print(
                        json.dumps(dict(uid=row["id"] + ":" + str(j), tiny=float(z.max()), tokens=total)),
                        file=f,
                    )
                seen += 1
            if (i + 1) % 10 == 0:
                print(i + 1, seen, "answers", round(time.monotonic() - start, 1), "s")
    dest.with_suffix(".tmp").replace(dest)
    stats = dict(
        answers=seen,
        cpu=time.process_time() - t,
        wall=time.monotonic() - start,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    Path("cache/listing_tiny_time.json").write_text(json.dumps(stats))
    print(stats)


if __name__ == "__main__":
    tiny_test()
