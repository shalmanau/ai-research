"""Verify the frozen packets and the ten signed ballots. No network or Python packages."""

import csv
import json
from itertools import combinations
from pathlib import Path
import statistics as st
import subprocess
import tempfile

from prepare import ROOT, sheets
from seal import DOMAIN, body, check, sha, need


def verified(folder=ROOT, sheets=sheets):
    keys = set()
    hashes = (folder / "received.txt").read_text().split()
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        tmp = Path(td)
        (tmp / "question.txt").write_bytes((ROOT / "question.txt").read_bytes())
        allowed = tmp / "keys"
        for (meta, text), h in zip(sheets(), hashes, strict=True):
            j = meta["judge"]
            base = folder / "votes" / j
            raw = (base / "answer.json").read_bytes()
            need(sha(raw) == h, j + " receipt")
            rec = check(text, raw)
            pub = (base / "public.pub").read_text().split()
            need(
                len(pub) == 3 and pub[0] == "ssh-ed25519" and pub[1] not in keys,
                j + " key",
            )
            keys.add(pub[1])
            (tmp / "sheet.txt").write_text(text)
            allowed.write_text("voter " + " ".join(pub[:2]) + "\n")
            subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-q",
                    "-f",
                    str(allowed),
                    "-I",
                    "voter",
                    "-n",
                    DOMAIN,
                    "-s",
                    str(base / "answer.sig"),
                ],
                input=body(tmp, raw),
                check=True,
            )
            codes = meta["codes"]
            order = rec["order"].split()
            yield dict(
                judge=j,
                take=rec["take"],
                rule=rec["rule"],
                risk=rec["risk"],
                order=[codes[k] for k in order],
                shown=list(codes.values()),
                reasons={codes[k]: rec["reason"][k] for k in order[:5]},
            )
    need(len(keys) == 10, "Expected ten voters")


def leaders(people, ids):
    f = {i: sum(p["order"][0] == i for p in people) for i in ids}
    return sorted(i for i in ids if f[i] == max(f.values()))


def calc(folder=ROOT, sheets=sheets):
    panel = list(verified(folder, sheets))
    rows = json.loads((ROOT / "cards.json").read_text())
    ids = [c["id"] for c in rows]
    need(len(ids) == len(set(ids)) == 50, "Expected fifty cards")
    for card in rows:
        k = card["id"]
        ranks = [p["order"].index(k) + 1 for p in panel]
        pos = [p["shown"].index(k) + 1 for p in panel]
        need(
            sorted((x - 1) // 5 for x in pos) == list(range(10)) and sum(pos) == 255,
            "Balance",
        )
        card.update(
            first=ranks.count(1),
            top5=sum(x <= 5 for x in ranks),
            mean=st.mean(ranks),
            median=st.median(ranks),
            ranks=ranks,
            positions=pos,
        )
    rows.sort(key=lambda c: (-c["top5"], c["mean"], c["id"]))
    top = leaders(panel, ids)
    m, n = len(panel), len(rows)
    W = (
        12
        * sum((sum(r["ranks"]) - m * (n + 1) / 2) ** 2 for r in rows)
        / (m * m * (n**3 - n))
    )
    common = []
    mirrors = []
    for a, b in combinations(panel, 2):
        overlap = len(set(a["order"][:5]) & set(b["order"][:5]))
        common.append(overlap)
        if a["shown"] == b["shown"][::-1]:
            mirrors.append(
                [a["judge"], b["judge"], overlap, a["order"][0] == b["order"][0]]
            )
    need(len(mirrors) == 5, "Missing mirrored orders")
    drop = {p["judge"]: leaders([x for x in panel if x != p], ids) for p in panel}
    null = json.loads((ROOT / "null.json").read_text())
    reference = {}
    for metric in ("first", "top5"):
        maximum = max(c[metric] for c in rows)
        counts = null[metric]
        need(sum(counts.values()) == null["repetitions"] == 100000, "Null sample size")
        reference[metric] = dict(
            maximum=maximum,
            panels_ge=sum(v for k, v in counts.items() if int(k) >= maximum),
        )
    return dict(
        cards=rows,
        judges=panel,
        leaders=top,
        leave_one_out=drop,
        kendall_w=W,
        overlap=st.mean(common),
        mirror_pairs=mirrors,
        reference=reference,
    )


def save(result, folder=ROOT):
    (folder / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    with (folder / "ranking.csv").open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "Код",
                "Тема",
                "Первое место",
                "В пятёрке",
                "Среднее",
                "Медиана",
                *(p["judge"] for p in result["judges"]),
                "Гипотеза",
                "Проверка",
            ]
        )
        for c in result["cards"]:
            out.writerow(
                [c[k] for k in ("id", "title", "first", "top5", "mean", "median")]
                + c["ranks"]
                + [c["hypothesis"], c["test"]]
            )
    for p in result["judges"]:
        print(p["judge"], " ".join(p["order"][:5]), p["take"])
    for c in result["cards"]:
        if c["top5"]:
            print(
                c["id"],
                c["first"],
                c["top5"],
                c["mean"],
                c["median"],
                c["ranks"],
                c["title"],
            )
    print({k: v for k, v in result.items() if k not in ("cards", "judges")})


if __name__ == "__main__":
    save(calc())
