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


from advisory import verify, PANELS, P
from collections import Counter

GROUPS = ["Проверка изображений","Jev и System 1","Циклические сети","Трансформеры вне LLM","Водяные знаки и диффузионные LLM","Диффузия вне текста и картинок","Две LLM по очереди","Деревья","Обучение с подкреплением"]

def write():
    a,b,p=check()
    review={}
    for g in PANELS:
        for i,v in verify(g).items():
            review[i]={**v,"role":g}
    decisions=verify("lead")
    need(set(review)==set(decisions)=={c["id"] for c in a["cards"]},"coverage")
    sources=P.read(ROOT/"sources.json")
    need(set(review)==set(sources),"missing research")
    need(Counter(c["tags"][0] for c in a["cards"])=={i:6 for i in range(1,10)},"primary groups")
    keys={P.read(ROOT/f"{g}.json")["keys"]["director" if g=="lead" else "reviewer"].split()[1] for g in (*PANELS,"lead")}
    keys.update((root/"votes"/m["judge"]/"public.pub").read_text().split()[1] for data,root in [(a,ROOT),(b,BASE)] for m in data["judges"])
    need(len(keys)==24,"signature keys")
    print("Verified 24 signatures,", len(review), "topic decisions")
    (ROOT/"comparison.json").write_text(json.dumps(p,ensure_ascii=False,indent=2)+"\n")
    board={i:dict(reviewer=review[i],lead=decisions[i]) for i in review}
    by_id={i["id"]:i for i in b["cards"]}
    order=sorted(a["cards"],key=lambda x:x["id"])
    vote={"run":"Рекомендован пилот","defer":"В резерве","stop":"Стоп"}
    lines=["# Как совет оценил 54 гипотезы", "",
        "У каждой темы приведены первые места, попадания в пятёрки и среднее место. Слева в каждой паре группа J с описанием опыта, справа группа K с одной гипотезой. По десять голосов в каждой. Порядок карточек соответствует списку направлений. Бюджеты ориентировочные, опыты не запускались.",
        "", "[Итоги и методика](README.md) · [Интерактивная версия](index.html) · [Сводка с планом](ranking.csv) · [Сводка без плана](sensitivity/ranking.csv)", "",
        "| Код | Тема | Первых | В пятёрке | Ср. место | Решение |","|---|---|---:|---:|---:|---|"]
    details=[]
    for card in order:
        i=card["id"]
        c=by_id[i]
        ratings=[f"{card[k]} / {c[k]}".replace(".",",") for k in ("first","top5","mean")]
        res=decisions[i]
        status="Вето" if review[i]["decision"]=="reject" else vote[res["action"]]
        lines.append(f"| [{i}](#{i.lower()}) | {card['title']} | "+" | ".join(ratings)+f" | {status} |")
        names=" × ".join(GROUPS[x-1] for x in card["tags"])
        s=sources[i]; r=review[i]
        details += [f"## {i}","",f"**{card['title']}** · {names}","",card["hypothesis"],"",card["test"],"",
            f"Близкая работа — [{s['source']}]({s['url']}). {s['delta']}","",
            "**Предварительная оценка пилота.** "+s['pilot'],"",f"**Рецензент {r['role'].upper()}.** "+r['reason']+" "+r['challenge'],"",
            f"**{status}.** "+res["reason"]+" "+res["alternative"],"",
            f"Первых мест — {ratings[0]}. Попаданий в пятёрки — {ratings[1]}. Среднее место — {ratings[2]}.",""]
    (ROOT/"hypotheses.md").write_text("\n".join(lines+[""]+details))
    html=(ROOT/"report.template").read_text()
    content=json.dumps([a,b,p,sources,board,GROUPS],ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    need(html.count("/*RESULTS*/")==1,"template")
    (ROOT/"index.html").write_text(html.replace("/*RESULTS*/",content))

if __name__=="__main__":
    write()
