"""Corpus assembly. Text and human annotations stay in cache, never in the export."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import warnings
import unicodedata

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import pysbd

CACHE = Path("cache")
SEG = pysbd.Segmenter(language="en", clean=False, char_span=True)
WORD = re.compile(r"[a-z0-9]+(?:[.’'-][a-z0-9]+)*", re.I)


def words(s):
    return WORD.findall(unicodedata.normalize("NFKC", s).casefold())


def hid(s):
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def shingles(s):
    w = words(s)
    return {hid(" ".join(w[i : i + 5])) for i in range(len(w) - 4)}


def ragtext(s):
    if s["task_type"] == "Summary":
        return "", [s["source_info"]]
    info = s["source_info"]
    return info["question"], [
        x.strip() for x in re.split(r"(?im)^\s*passage\s+\d+\s*:", info["passages"]) if x.strip()
    ]


def trim(s, start, end):
    while start < end and s[start].isspace():
        start += 1
    while end > start and s[end - 1].isspace():
        end -= 1
    return (start, end)


def segment(s):
    out = []
    prev = 0
    for span in SEG.segment(s):
        if span.start < prev:
            continue
        if s[prev : span.start].strip():
            out.append(trim(s, prev, span.start))
        if span.sent.strip():
            out.append(trim(s, span.start, span.end))
        prev = span.end
    if s[prev:].strip():
        out.append(trim(s, prev, len(s)))
    if "".join("".join(s[a:b].split()) for a, b in out) != "".join(s.split()):
        raise RuntimeError("segmentation lost non-whitespace")
    return out


def rag_spans(row):
    s = row["response"]
    labs = []
    for z in row["labels"]:
        a, b = z["start"], z["end"]
        if s[a:b] != z["text"]:
            raise ValueError(f"{row['id']} annotation offset")
        a, b = trim(s, a, b)
        if b > a:
            labs.append((a, b, z.get("implicit_true", False), "Conflict" in z["label_type"]))
    out = []
    for a, b in segment(s):
        hits = [l for l in labs if l[0] < b and a < l[1]]
        out.append(
            [
                a,
                b,
                int(any(not h[2] for h in hits)),
                int(bool(hits)),
                int(any(h[3] and not h[2] for h in hits)),
            ]
        )
    return out


def frank_text(row):
    spans = []
    text = ""
    for piece, ann in zip(row["summary_sentences"], row["summary_sentences_annotations"], strict=True):
        if not piece.strip():
            continue
        if text:
            text += " "
        a = len(text)
        text += piece.strip()
        votes = sum(any(k != "NoE" for k in ks) for ks in ann.values())
        err = int(2 * votes > len(ann))
        spans.append([a, len(text), err, err, -1])
    return text, spans


def ordinary_fields(obj):
    """Retain only features, IDs and split flags when building a remote inference cache."""
    if "source_id" in obj and "response" in obj:
        return {k: obj[k] for k in ("id", "source_id", "model", "quality", "response", "split")}
    if "summary_sentences" in obj and "hash" in obj:
        return {k: obj[k] for k in ("hash", "split", "model_name", "article", "summary_sentences")}
    return obj


def blind_frank(row):
    text = ""
    spans = []
    for piece in row["summary_sentences"]:
        if piece.strip():
            if text:
                text += " "
            a = len(text)
            text += piece.strip()
            spans.append([a, len(text), None, None, None])
    return text, spans


def get(raw, blind=False):
    with open(CACHE / raw, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line, object_hook=ordinary_fields if blind else None)


def prepare(blind=False):
    sources = {x["source_id"]: x for x in get("rag/source_info.jsonl") if x["task_type"] in ("QA", "Summary")}
    rag = defaultdict(list)
    for x in get("rag/response.jsonl", blind=blind):
        if x["source_id"] in sources and x["quality"] == "good":
            rag[x["source_id"]].append(x)
    text = {k: ragtext(s) for k, s in sources.items()}
    text_key = {k: hid(" ".join(words(" ".join(ps)))) for k, (_, ps) in text.items()}
    test_keys = set()
    for k, rs in rag.items():
        assert len({r["split"] for r in rs}) == 1
        if rs[0]["split"] == "test":
            test_keys.add(text_key[k])
    frank = defaultdict(list)
    with open(CACHE / "frank/human_annotations_sentence.json") as fd:
        for x in json.load(fd, object_hook=ordinary_fields if blind else None):
            frank[x["hash"]].append(x)
    # Exact Jaccard filtering: at most 20% of unique shingles can be absent.
    # A query must intersect any prefix of floor(0.20*m)+1 of them.
    idx = defaultdict(set)
    fs = {}
    for k, rs in frank.items():
        assert len({r["split"] for r in rs}) == 1
        fs[k] = shingles(rs[0]["article"])
        for g in sorted(fs[k])[: len(fs[k]) // 5 + 1]:
            idx[g].add(k)
    overlaps = set()
    for _, ps in text.values():
        g = shingles(" ".join(ps))
        candidates = {key for v in g for key in idx.get(v, ())}
        for c in candidates:
            if len(fs[c]) * 0.8 <= len(g) <= len(fs[c]) * 1.25:
                i = len(g & fs[c])
                if i >= 0.8 * (len(g) + len(fs[c]) - i):
                    overlaps.add(c)
    print("FRANK near-duplicate articles removed", len(overlaps))
    reports = Counter()
    # Grouped by source once to avoid duplicating raw contexts.
    splits = ("fit", "dev", "ragtest", "frankdev", "franktest")
    outs = {s: open(CACHE / f"{s}.jsonl", "w", encoding="utf-8") for s in splits}

    def record(split, key, task, domain, q, ps, answers):
        assert all(a["spans"] for a in answers), (key, answers)
        reports[split, task, domain, "sources"] += 1
        reports[split, task, domain, "answers"] += len(answers)
        reports[split, task, domain, "sentences"] += sum(len(a["spans"]) for a in answers)
        print(
            json.dumps(
                dict(source=key, task=task, domain=domain, question=q, passages=ps, answers=answers),
                ensure_ascii=False,
            ),
            file=outs[split],
        )

    for key, rs in rag.items():
        if rs[0]["split"] == "test":
            split = "ragtest"
        elif text_key[key] in test_keys:
            print("duplicate training source removed", key)
            continue
        else:
            split = "dev" if text_key[key] % 5 == 0 else "fit"
        if blind and split == "fit":
            record(split, "r" + key, sources[key]["task_type"], sources[key]["source"], *text[key], [])
            continue
        answers = [
            dict(
                id=r["id"],
                model=r["model"],
                text=r["response"],
                spans=(
                    [[a, b, None, None, None] for a, b in segment(r["response"])] if blind else rag_spans(r)
                ),
            )
            for r in rs
            if r["response"].strip()
        ]
        if answers:
            record(split, "r" + key, sources[key]["task_type"], sources[key]["source"], *text[key], answers)
    for key, rs in frank.items():
        if key in overlaps:
            continue
        answers = []
        for r in rs:
            body, spans = blind_frank(r) if blind else frank_text(r)
            if spans:
                answers.append(
                    dict(id=key + "-" + r["model_name"], model=r["model_name"], text=body, spans=spans)
                )
        if answers:
            domain = "XSum" if len(key) == 8 else "CNNDM"
            record(
                "franktest" if rs[0]["split"] == "test" else "frankdev",
                "f" + key,
                domain,
                domain,
                "",
                [rs[0]["article"]],
                answers,
            )
    for f in outs.values():
        f.close()
    print("Split totals by task and domain")
    for item in sorted(reports):
        print(*item, reports[item])
    # IDF fitted to fit sources only; excludes held-out sources, including FRANK.
    freq = Counter()
    n = 0
    for x in get("fit.jsonl"):
        n += 1
        freq.update(set(words(" ".join(x["passages"]))))
    (CACHE / "idf.json").write_text(json.dumps([n, dict(sorted(freq.items()))]))
    (CACHE / "prepared").write_text("ok\n")


if __name__ == "__main__":
    prepare()
