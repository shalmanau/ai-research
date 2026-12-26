"""Build a no-network HTML reviewer from the very same English field vocabulary."""

import argparse
import gzip
import json
from pathlib import Path
from listing_signals import PATS, BOUNDARY, BEFORE, AFTER, HEDGE, DIRECT, PARKING, AMBIENCE, Listing
from review_listing import FIELDS, checks_for

TITLES = {
    "wifi": "Wi-Fi",
    "reservations": "Бронирование",
    "outdoor": "Столики на улице",
    "takeout": "Еда навынос",
    "groups": "Подходит для групп",
    "music": "Музыка",
    "parking": "Парковка в целом",
    "garage": "Парковка в гараже",
    "street": "На улице",
    "validated": "Возмещение платы",
    "lot": "Стоянка",
    "valet": "Услуги парковщика",
    "divey": "В стиле дайв-бара",
    "hipster": "Хипстерское",
    "casual": "Неформальное",
    "touristy": "Туристическое",
    "trendy": "Модное",
    "intimate": "Камерное",
    "romantic": "Романтическое",
    "classy": "Элегантное",
    "upscale": "Премиальное",
}


def select(names):
    result = []
    for key in names:
        result.append(
            f'<label>{TITLES[key]}<select id="attr-{key}">'
            '<option value="0">Нет сведений</option><option value="1">Да</option>'
            '<option value="-1">Нет</option></select></label>'
        )
    return "".join(result)


def build():
    assert set(TITLES) == set(PATS) == set(FIELDS)
    settings = dict(
        patterns=PATS,
        boundary=BOUNDARY.pattern,
        before=BEFORE.pattern,
        after=AFTER.pattern,
        hedge=HEDGE.pattern,
        titles=TITLES,
        fields=FIELDS,
        direct=DIRECT,
        parking=PARKING,
        ambience=AMBIENCE,
    )
    packed = json.dumps(settings, ensure_ascii=False, separators=(",", ":"))
    assert "<" not in packed
    page = Path("listing_tool_template.html").read_text()
    for key, value in [
        ("/*LOGIC*/", packed),
        ("<!--MAIN-->", select(("wifi", *DIRECT))),
        ("<!--PARKING-->", select(("parking", *PARKING))),
        ("<!--AMBIENCE-->", select(AMBIENCE)),
    ]:
        assert page.count(key) == 1
        page = page.replace(key, value)
    Path("listing_tool.html").write_text(page)


def cases():
    from listing_input import data
    from corpus import segment

    index = {"attributes." + name: key for key, name in FIELDS.items()}
    names = {"да": 1, "нет": -1, "нет сведений": 0}
    total = 0
    with gzip.open("cache/browser_cases.jsonl.gz", "wt", encoding="utf-8") as f:
        for key, source, answers in data("test", blind=True):
            info = source["source_info"]
            listing = Listing(info, key)
            review = " ".join(
                str(r.get("review_text") or "") for r in info.get("review_info", []) if isinstance(r, dict)
            )
            rows = []
            for ans in answers:
                assert "labels" not in ans
                text = ans["response"]
                for a, b in segment(text):
                    snippet = text[a:b]
                    flags = checks_for(snippet, listing)
                    expected = sorted(
                        [
                            index[r["field"]],
                            names[r["assertion"]],
                            names[r["recorded"]],
                            r["mentioned_in_customer_reviews"],
                        ]
                        for r in flags
                    )
                    rows.append([snippet, expected])
            total += len(rows)
            print(json.dumps(dict(attributes=info["attributes"], review=review, rows=rows)), file=f)
    assert total == 8227
    print("Prepared local comparison inputs, without labels", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cases", action="store_true", help="also prepare private cache cases for offline JS parity tests"
    )
    args = p.parse_args()
    build()
    if args.cases:
        cases()
