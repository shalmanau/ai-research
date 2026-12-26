"""Embed six real, deterministic model scores on fictional examples in an offline page."""

from pathlib import Path
import json
import lightgbm as lgb
from review_listing import run


def render():
    model = lgb.Booster(model_file="models/listing_ternary.txt")
    values = {"absent": None, "no": "no", "free": "free"}
    lines = []
    for field, v in values.items():
        for claim, verb in {"deny": "does not offer", "affirm": "offers"}.items():
            lines.append(
                json.dumps(
                    {
                        "id": field + "_" + claim,
                        "record": {
                            "name": "Glassleaf Cafe",
                            "attributes": {
                                "WiFi": v,
                                "RestaurantsReservations": False,
                                "OutdoorSeating": True,
                            },
                        },
                        "answer": f"The cafe {verb} Wi-Fi. Outdoor seating is available.",
                    }
                )
            )
    data = {}
    for x in run(lines, model, 12):
        if x["sentence"] != 1:
            continue
        field, claim = x["id"].split("_")
        state = "match" if not x["check"] else "no_data" if field == "absent" else "conflict"
        assert state == (
            "no_data"
            if field == "absent"
            else "match" if (field == "free") == (claim == "affirm") else "conflict"
        )
        data[x["id"]] = dict(text=x["text"], source=values[field], risk=x["risk_score"], state=state)
    if len(data) != 6:
        raise ValueError("Incomplete demo")
    out = (
        Path("listing_demo_template.html")
        .read_text()
        .replace("/*DATA*/", json.dumps(data, ensure_ascii=False))
    )
    Path("listing_demo.html").write_text(out)


if __name__ == "__main__":
    render()
