"""Offline lexical review queue for user-supplied English JSONL. No API calls."""

import argparse
import gzip
import html
import json
import math
from pathlib import Path
import struct
import sys
import lightgbm as lgb
import numpy as np
from corpus import hid, segment, words
from features import Evidence, norm, STOP

MODELS = Path(__file__).resolve().parent / "models"


class Weight:
    def __init__(self, src):
        data = gzip.decompress(Path(src).read_bytes())
        self.n = struct.unpack_from("<I", data)[0]
        self.table = {k: 1 + math.log((self.n + 1) / (v + 1)) for k, v in struct.iter_unpack("<QH", data[4:])}

    def get(self, k, default):
        return self.table.get(hid(k), default)


def examples(lines):
    seen = set()
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict):
            raise ValueError(f"line {i}: expected a JSON object")
        source = str(r.get("id", str(i))).strip()
        if not source or source in seen:
            raise ValueError(f"line {i}: missing or duplicate id")
        seen.add(source)
        q = r.get("question", "")
        ps = r.get("passages")
        raw = r.get("answer", "")
        if not isinstance(q, str) or not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"line {i}: expected text in answer and optional question")
        if not isinstance(ps, list) or not ps or not all(isinstance(p, str) and p.strip() for p in ps):
            raise ValueError(f"line {i}: expected nonempty passages array of strings")
        x = dict(
            source=source,
            domain="local",
            task="QA" if q.strip() else "Summary",
            question=q.strip(),
            passages=ps,
        )
        ans = dict(id=source, model="unspecified", text=raw, spans=[[a, b, 0, 0, 0] for a, b in segment(raw)])
        yield x, ans


def quotes(e, text):
    q = {norm(w) for w in words(text)}
    q = (q - STOP) or q
    rank, score, count = e.retrieve(q)
    if not rank or not score[rank[0]]:
        return []
    first = rank[0]
    missing = q - set(e.windows[first][4])
    second, ss, _ = e.retrieve(missing)
    selected = [first] + ([second[0]] if second and ss[second[0]] > 0 else [])
    return [
        dict(passage=p + 1, start=a, end=b, quote=s) for p, a, b, s, _ in (e.windows[idx] for idx in selected)
    ]


def review(items, budget, policy):
    model = lgb.Booster(model_file=str(MODELS / "lexical_full.txt"))
    fields = model.feature_name()
    weights = Weight(MODELS / "term_df.bin.gz")
    rows = []
    vectors = []
    for x, ans in items:
        e = Evidence(x, statistics=(weights.n, weights))
        for i, (a, b, *_) in enumerate(ans["spans"]):
            _, d, _ = e.features(ans, i)
            text = ans["text"][a:b]
            rows.append(
                dict(
                    id=x["source"],
                    sentence_index=i,
                    start=a,
                    end=b,
                    sentence=text,
                    context=quotes(e, text),
                    tie=hid(f"tie-{x['source']}:{i}"),
                )
            )
            vectors.append([d[k] for k in fields])
    if not rows:
        raise ValueError("No sentences found")
    p = model.predict(np.array(vectors), num_threads=1)
    counts = {}
    for i in np.lexsort(([r["tie"] for r in rows], -p)):
        row = rows[i]
        key = row["id"]
        rank = counts.get(key, 0)
        counts[key] = rank + 1
        score = float(p[i])
        if policy == "discount":
            priority = math.log(max(score, 1e-12)) - rank * math.log(2)
        elif policy == "one":
            priority = score + 2 * int(rank == 0)
        elif policy == "all":
            priority = score
        else:
            raise ValueError(policy)
        row.update(risk_score=round(score, 6), priority=priority)
    rows.sort(key=lambda r: (-r["priority"], r["tie"]))
    selected = rows[:budget]
    for i, r in enumerate(selected):
        r.update(rank=i + 1)
        del r["tie"], r["priority"]
    return selected, len(rows), len(counts)


def html_page(selected, n_sentences, n_answers, policy):
    esc = lambda text: html.escape(str(text), quote=True)
    names = {
        "discount": "Повторные сигналы получают половину приоритета",
        "one": "Сначала разные ответы",
        "all": "Сначала самые подозрительные предложения",
    }
    cards = []
    for r in selected:
        quotes_html = "".join(
            f'<div class="quote"><b>Источник {q["passage"]} · символы {q["start"]}–{q["end"]}</b><p>{esc(q["quote"])}</p></div>'
            for q in r["context"]
        )
        if not quotes_html:
            quotes_html = "<p>Подходящего отрывка не найдено. Проверьте весь источник.</p>"
        cards.append(
            f'<article><div class="top"><b>№ {r["rank"]}</b> {esc(r["id"])} · предложение {r["sentence_index"]+1}</div><h2>{esc(r["sentence"])}</h2><details open><summary>Сопоставить с текстом</summary>{quotes_html}</details></article>'
        )
    css = """*{box-sizing:border-box}body{margin:0 auto;padding:36px 22px 64px;max-width:900px;color:#152f33;background:#f3f5ef;font:17px/1.53 system-ui,sans-serif}
    main,header{max-width:780px;margin:auto}h1{font-size:clamp(34px,6vw,52px);line-height:1.04;font-weight:720;letter-spacing:-.05em;margin:12px 0 20px}
    header div{font-weight:680;color:#196454}p{margin:8px 0}article{background:white;border:1px solid #d6e0d9;border-radius:16px;padding:24px;margin-top:20px;overflow-wrap:anywhere}
    h2{font-size:21px;font-weight:580;line-height:1.4;margin:18px 0 22px}summary{cursor:pointer;color:#196454;font-weight:650}summary:focus-visible{outline:2px solid #196454}
    .quote{margin:16px 0 0;padding-left:14px;border-left:3px solid #a6c8bc}.quote b,.top{font-size:14px;color:#446266}
    .top b{margin-right:12px;color:#963711}footer{margin-top:24px;color:#446266;font-size:15px}@media print{body{padding:0;background:#fff}article{break-inside:avoid}}"""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>Очередь проверки</title><style>{css}</style></head>
    <body><header><div>Локальная проверка · {esc(names[policy])}</div><h1>Что проверить в ответах</h1><p>Показано {len(selected)} из {n_sentences} предложений. Всего ответов в исходной очереди — {n_answers}.</p><p>Модель отмечает текст для ручной проверки. Даже высокий приоритет не означает, что в предложении есть ошибка.</p></header>
    <main>{''.join(cards)}<footer>Английские тексты · лексический поиск по вашим материалам. В отрывках могут отсутствовать важные оговорки. Проверьте оригинал, прежде чем исправлять ответ.</footer></main></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSONL file or - for stdin")
    parser.add_argument("--budget", type=int, default=5, help="number of sentences to review")
    parser.add_argument("--policy", choices=["one", "discount", "all"], default="one")
    parser.add_argument("--html", help="create a local, self-contained HTML page at this path")
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    if args.input == "-":
        result = review(examples(sys.stdin), args.budget, args.policy)
    else:
        with open(args.input, encoding="utf-8") as f:
            result = review(examples(f), args.budget, args.policy)
    if args.html:
        with open(args.html, "x", encoding="utf-8") as f:
            f.write(html_page(*result, args.policy))
    else:
        for row in result[0]:
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
