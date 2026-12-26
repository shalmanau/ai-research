"""Reproducible, source-local evidence alignment and sentence risk features."""

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
import math
import random
import re
import numpy as np
from corpus import CACHE, WORD, words, hid

STOP = set("""i me my mine myself we us our ourselves you your he him his she her it its they
their them what which who whom this that these those am is are was were be been being have
has had having do does did doing a an the and but if or because as until while of at by for
with about against between into through during before after above below to from up down in out
on off over under again further then once here there when where why how all both each few more
most other some such only own same so than too very can will just should now may according
following text information passages answer based given passage provided states also""".split())
NEG = set("not no never without none neither nor cannot can't won't didn't doesn't except".split())


def norm(word):
    return word.casefold().removesuffix("'s").removesuffix("’s")


def numeric(w):
    return any(c.isdigit() for c in w)


@lru_cache(maxsize=1)
def idf():
    n, f = json.loads((CACHE / "idf.json").read_text())
    return n, {k: 1 + math.log((n + 1) / (v + 1)) for k, v in f.items()}


class Evidence:
    def __init__(self, x, statistics=None):
        self.x = x
        self.windows = []
        self.loc = defaultdict(list)
        self.shuffled = defaultdict(list)
        self.n, self.weight = idf() if statistics is None else statistics
        self.oov = 1 + math.log(self.n + 1)
        self.question = set(map(norm, words(x["question"])))
        self.total = 0
        self.bigrams = set()
        self.unigrams = set()
        rng = random.Random(hid(x["source"]))
        for p, s in enumerate(x["passages"]):
            terms = list(WORD.finditer(s))
            tok = [norm(m.group()) for m in terms]
            self.total += len(tok)
            self.unigrams.update(tok)
            self.bigrams.update(zip(tok, tok[1:]))
            sh = tok.copy()
            rng.shuffle(sh)
            for i, (w, sw) in enumerate(zip(tok, sh)):
                self.loc[w].append((p, i))
                self.shuffled[sw].append((p, i))
            if not terms:
                continue
            starts = list(range(0, max(1, len(tok) - 48 + 1), 28))
            if starts[-1] + 48 < len(tok):
                starts.append(len(tok) - 48)
            for i in starts:
                j = min(i + 48, len(tok))
                a, b = terms[i].start(), terms[j - 1].end()
                tf = Counter(tok[i:j])
                self.windows.append((p, a, b, s[a:b], tf))
        if not self.windows:
            self.windows.append((0, 0, 0, "-", Counter()))
        self.avg_len = max(1, self.total / len(self.windows))
        self.index = defaultdict(list)
        for i, (_, a, b, t, tf) in enumerate(self.windows):
            for w, freq in tf.items():
                self.index[w].append(
                    (i, (2.2 * freq) / (freq + 1.2 * (0.25 + 0.75 * sum(tf.values()) / self.avg_len)))
                )

    def iw(self, k):
        return self.weight.get(k, self.oov)

    def retrieve(self, query, raw=None):
        scores = [0.0] * len(self.windows)
        counts = [0.0] * len(scores)
        for w in sorted(query):
            for ix, coef in self.index.get(w, ()):
                scores[ix] += self.iw(w) * coef
                counts[ix] += self.iw(w)
        ordered = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return ordered, scores, counts

    def features(self, ans, i):
        a, b, y, yall, conflict = ans["spans"][i]
        sent = ans["text"][a:b]
        seq = WORD.findall(sent)
        tok = [norm(w) for w in seq]
        content = sorted({w for w in tok if w not in STOP})
        digits = [w for w in content if numeric(w)]
        names = {
            norm(w)
            for j, w in enumerate(seq)
            if (j > 0 and w[0].isupper() or w.isupper()) and norm(w) not in STOP
        }
        q = set(content) or set(tok)
        rank, sc, count = self.retrieve(q)
        ix = rank[0]
        common = q & self.unigrams
        weight = sum(map(self.iw, sorted(q))) or 1
        covered = sum(map(self.iw, sorted(common)))
        bigrams = list(zip(tok, tok[1:]))
        d = {
            "length": len(tok),
            "n_content": len(content),
            "source_length": self.total,
            "num_passages": len(self.x["passages"]),
            "n_sentences": len(ans["spans"]),
            "position": i / max(1, len(ans["spans"]) - 1),
            "is_qa": int(bool(self.x["question"])),
            "unseen_ratio": 1 - len(common) / max(1, len(q)),
            "unseen_idf": 1 - covered / weight,
            "local_missing": 1 - max(count) / weight,
            "top_missing": 1 - count[ix] / weight,
            "oov_names": len(names - self.unigrams),
            "names": len(names),
            "digits": len(digits),
            "novel_digits": len(set(digits) - self.unigrams) / max(1, len(digits)),
            "bigram_novelty": 1 - sum(w in self.bigrams for w in bigrams) / max(1, len(bigrams)),
            "question_overlap": len(q & self.question) / max(1, len(q)),
            "bm25": sc[ix] / weight,
            "bm25_second": sc[rank[min(1, len(rank) - 1)]] / weight,
            "negations": len(q & NEG),
            "avg_idf": weight / max(1, len(q)),
        }
        anchors = sorted(
            common, key=lambda w: (-(self.iw(w) + 1.5 * (w in names) + 3 * (numeric(w) or w in NEG)), w)
        )[:8]
        d["n_pairs"] = len(anchors) * (len(anchors) - 1) // 2
        for prefix, loc in [("pair_", self.loc), ("placebo_", self.shuffled)]:
            pairs = 0.0
            isolated = 0.0
            cross = 0.0
            dist = 0.0
            separated = 0.0
            mismatch = 0.0
            for u, v in combinations(anchors, 2):
                wt = self.iw(u) * self.iw(v)
                pairs += wt
                close = closest(loc[u], loc[v])
                isolated += wt * int(close > 40)
                cross += wt * int(close >= 10**8)
                dist += wt * math.log(1 + min(close, 200))
                if u in names or v in names or numeric(u) or numeric(v) or u in NEG or v in NEG:
                    mismatch += wt * int(close > 40)
                first, second = None, None
                for j in rank:
                    p, start, end, _, bag = self.windows[j]
                    if first is None and (u in bag if prefix == "pair_" else any(k == p for k, _ in loc[u])):
                        first = p
                    if second is None and (v in bag if prefix == "pair_" else any(k == p for k, _ in loc[v])):
                        second = p
                    if first is not None and second is not None:
                        break
                separated += wt * int(first != second)
            for k, val in [
                ("isolated", isolated),
                ("cross", cross),
                ("distance", dist),
                ("different_passages", separated),
                ("key_mismatch", mismatch),
            ]:
                d[prefix + k] = val / (pairs or 1)
        meta = dict(
            uid=f"{ans['id']}:{i}",
            source=self.x["source"],
            task=self.x["task"],
            domain=self.x["domain"],
            model=ans["model"],
            a=a,
            b=b,
            y=y,
            yall=yall,
            conflict=conflict,
            words=max(1, len(sent.split())),
        )
        windows = [self.windows[j] for j in rank[:3]]
        for k in range(3):
            meta.update(
                {
                    f"{name}_{k}": value
                    for name, value in zip(
                        ("passage", "start", "end"), windows[k][:3] if k < len(windows) else [-1] * 3
                    )
                }
            )
        return meta, d, [(w[3], sent) for w in windows]


def closest(loc1, loc2):
    if len(loc1) > len(loc2):
        loc1, loc2 = loc2, loc1
    ans = 10**8
    for p, i in loc1:
        j = bisect_left(loc2, (p, i))
        if j < len(loc2) and loc2[j][0] == p:
            ans = min(ans, abs(i - loc2[j][1]))
        if j and loc2[j - 1][0] == p:
            ans = min(ans, abs(i - loc2[j - 1][1]))
        if ans <= 1:
            break
    return ans


def extract_source(x, nli):
    e = Evidence(x)
    rows = []
    pairs = []
    for a in x["answers"]:
        for i in range(len(a["spans"])):
            meta, d, toks = e.features(a, i)
            rows.append((meta, d, len(pairs), len(pairs) + len(toks)))
            pairs.extend(toks)
    prob = nli(pairs)
    for meta, d, i, j in rows:
        p = prob[i:j]
        d.update(
            nli_top_e=float(p[0, 1]),
            nli_top_c=float(p[0, 0]),
            nli_max_e=float(p[:, 1].max()),
            nli_max_c=float(p[:, 0].max()),
            nli_mean_e=float(p[:, 1].mean()),
            nli_mean_c=float(p[:, 0].mean()),
            nli_max_margin=float((p[:, 1] - p[:, 0]).max()),
        )
        meta["nli_witness"] = int(np.argmax(p[:, 1]))
    return [(m, d) for m, d, _, _ in rows]
