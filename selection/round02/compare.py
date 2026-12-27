"""Independent paired checks, output for readers and a fully local report."""

import json
from pathlib import Path
from statistics import mean
from audit import calc, ROOT
from short import BASE, frozen
from seal import need


def check():
    full = calc()
    brief = calc(BASE, frozen)
    pubs = set()
    for data, folder in [(full, ROOT), (brief, BASE)]:
        need(data == json.loads((folder / "results.json").read_text()), "Stale results")
        for p in data["judges"]:
            pubs.add(
                (folder / "votes" / p["judge"] / "public.pub").read_text().split()[1]
            )
        need(sum(c["first"] for c in data["cards"]) == 10, "First votes")
        need(sum(c["top5"] for c in data["cards"]) == 50, "Shortlists")
    need(len(pubs) == 20, "Repeated public key")
    pairs = []
    for a, b in zip(full["judges"], brief["judges"], strict=True):
        need(a["shown"] == b["shown"], "Mismatched positions")
        common = sorted(set(a["order"][:5]) & set(b["order"][:5]))
        pairs.append(
            dict(
                full=a["judge"],
                brief=b["judge"],
                first_a=a["order"][0],
                first_b=b["order"][0],
                overlap=common,
            )
        )
    return (
        full,
        brief,
        dict(
            pairs=pairs,
            mean_overlap=mean(len(p["overlap"]) for p in pairs),
            same_top=sum(p["first_a"] == p["first_b"] for p in pairs),
        ),
    )


def write():
    a, b, p = check()
    print(p)
    (ROOT / "comparison.json").write_text(
        json.dumps(p, ensure_ascii=False, indent=2) + "\n"
    )
    by_id = {c["id"]: c for c in b["cards"]}
    text = [
        "# Все 50 гипотез и способы проверки",
        "",
        "В обеих группах по десять голосов. Слева в каждой паре показан результат с описанием опыта, справа — без него. Порядок строк соответствует частоте попадания в первую пятёрку в основном голосовании. Названия даны для чтения после отбора. [Отчёт и ограничения](README.md) · [Интерактивная версия](index.html)",
        "",
        "| Код | Тема | Первых мест | В пятёрке | Среднее место |",
        "|---|---|---:|---:|---:|",
    ]
    refs = json.loads((ROOT / "sources.json").read_text())
    need(set(refs) == set(by_id), "Literature coverage")
    details = []
    for c in a["cards"]:
        k = c["id"]
        d = by_id[k]
        scores = [
            f"{c[metric]} / {d[metric]}".replace(".", ",")
            for metric in ["first", "top5", "mean"]
        ]
        text.append(f"| [{k}](#{k.lower()}) | {c['title']} | {' | '.join(scores)} |")
        details += [
            f"## {k}",
            "",
            f"**{c['title']}**",
            "",
            c["hypothesis"],
            "",
            c["test"],
            "",
            f"Близкая работа — [{refs[k]['source']}]({refs[k]['url']}).",
            "",
            refs[k]["delta"],
            "",
            f"В первой пятёрке с планом и без него — {scores[1]}. Первых мест — {scores[0]}. Среднее место — {scores[2]}.",
            "",
        ]
    (ROOT / "hypotheses.md").write_text("\n".join(text + [""] + details))
    html = (ROOT / "report.template").read_text()
    content = json.dumps([a, b, p, refs], ensure_ascii=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (ROOT / "index.html").write_text(html.replace("/*RESULTS*/", content))


if __name__ == "__main__":
    write()
