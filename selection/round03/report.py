"""Verify the paired ranking and signed decisions, then render the detailed report."""
from advisory import verify, P, HERE
from audit import calc
from short import BASE, frozen

j, k = calc(), calc(BASE, frozen)
for folder,data in [(HERE,j),(BASE,k)]:
    P.require(data==P.read(folder/"results.json"),"stale scores")
keys={(p/"public.pub").read_text().split()[1] for f in [HERE,BASE] for p in (f/"votes").iterdir() if p.is_dir()}
P.require(len(keys)==20,"duplicate key")
pairs=list(zip(j["judges"],k["judges"],strict=True))
P.require(all(x["shown"]==y["shown"] for x,y in pairs),"order")
equal=sum(x["order"][0]==y["order"][0] for x,y in pairs)
r,d=verify("reviewer"),verify("director")
refs=P.read(HERE/"dossiers.json")

out=["# Пять вопросов об ИИ · Подробные результаты",
     "K видели исходные вопросы, J видели вопросы и предложенные планы. "
     "В каждой группе по десять отдельных запусков одной модели без истории чата. "
     "Рецензент и руководитель получили научные досье без рейтингов. "
     "Все цены, пороги и предполагаемые эффекты относятся к будущим опытам.",
     "| Группа | Тема | Первых | Вторых | Среднее место | Готовы взяться среди поставивших первой |\n"
     "|---|---|---:|---:|---:|---:|"]
for g,code in [(k,"K"),(j,"J")]:
    for c in sorted(g["cards"],key=lambda a:a["id"]):
        ready=sum(v["take"] and v["order"][0]==c["id"] for v in g["judges"])
        out[-1]+=f'\n| {code} | {c["id"]} · {c["title"]} | {c["first"]} | {c["ranks"].count(2)} | {c["mean"]:.1f} | {ready if c["first"] else "—"} |'.replace(".",",")
out.append(f"При одинаковом порядке первое место совпало в {equal} парах из 10.")
for g,code in [(k,"K"),(j,"J")]:
    same=sum(x==g["leaders"] for x in g["leave_one_out"].values())
    out.append(f'{code}. Согласованность Кендалла W равна {g["kendall_w"]:.3f}. При исключении по одному бюллетеню состав лидеров сохраняется в {same} случаях из 10.')
for c in sorted(j["cards"],key=lambda a:a["id"]):
    n=c["id"]
    ref=refs[n]
    choice="Пилот рекомендован" if d[n]["action"]=="run" else "Пилот отклонён"
    review="допустить" if r[n]["decision"]=="allow" else "отклонить"
    out += [f'## {n} · {c["title"]} · {choice}',"**Исходный вопрос**",c["hypothesis"],
            "**В группе J к вопросу добавлялся этот план**", c["test"],"**Научное досье**"]
    for field,name in [("hypothesis","Механизм"),("capability","Возможность"),("prior_art","Предшественники"),("baseline","Сравнение"),("metric","Метрика"),("falsifier","Условия отказа"),("pilot","Ресурсы и границы пилота")]:
        out.append(f"**{name}.** {ref[field]}")
    out += [" · ".join(f"[arXiv {url.split('/')[-1]}]({url})" for url in ref["urls"]),
            f"**Рецензент рекомендует {review}.** "+r[n]["reason"],r[n]["challenge"],
            "**Руководитель.** "+d[n]["reason"], d[n]["alternative"]]
out += ["## Все бюллетени","Порядок дан по буквам вопросов. В комментариях сохранены исходные анонимные коды оценщика, ключ сопоставления приведён в каждой строке."]
codes=P.read(HERE/"lock.json")["sheets"]
for v in k["judges"]+j["judges"]:
    id=v["judge"]
    labels={b:a for a,b in codes[int(id[1:])-1]["codes"].items()}
    out += [f"### {id} · "+" → ".join(v["order"]),v["rule"]]
    for n in v["order"]:
        out.append(f"**{n} ({labels[n]}).** "+v["reasons"][n])
    out+=["**Главное возражение.** "+v["risk"],"Взялся бы за первую тему — "+("да." if v["take"] else "нет.")]
(HERE/"details.md").write_text("\n\n".join(out)+"\n")
print("OK · 20 ballots, 2 advisory votes,",equal,"paired first choices")
