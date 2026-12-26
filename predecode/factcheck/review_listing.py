"""Read English business descriptions locally and list source fields to check."""

import argparse
import json
from pathlib import Path
import sys
import lightgbm as lgb
import numpy as np
from corpus import segment, hid
from listing_signals import Listing, mentions, DIRECT, PARKING, AMBIENCE

FIELDS = {
    **DIRECT,
    "wifi": "WiFi",
    "parking": "BusinessParking",
    **{k: "BusinessParking." + k for k in PARKING},
    **{k: "Ambience." + k for k in AMBIENCE},
}


def checks_for(text, listing):
    issues = []
    for kind, claim in mentions(text).items():
        state = listing.states[kind]
        if claim == 0 or claim == state:
            continue
        issues.append(
            dict(
                field="attributes." + FIELDS[kind],
                assertion="да" if claim > 0 else "нет",
                recorded={0: "нет сведений", -1: "нет", 1: "да"}[state],
                reason="проверить по отзывам или уточнить" if state == 0 else "расхождение с карточкой",
                mentioned_in_customer_reviews=kind in listing.review_mentions,
            )
        )
    return issues


def run(lines, model, budget):
    cols = model.feature_name()
    rows = []
    vectors = []
    seen = set()
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        row = json.loads(line)
        key = str(row.get("id", i + 1))
        if key in seen:
            raise ValueError("Duplicate record ID")
        seen.add(key)
        info = row["record"]
        if not isinstance(info, dict) or not isinstance(info.get("attributes"), dict):
            raise ValueError("record.attributes should be an object")
        listing = Listing(info, key)
        text = row["answer"]
        spans = segment(text)
        for j, (a, b) in enumerate(spans):
            full = text[a:b]
            features = listing.scan(full, j, len(spans))
            vectors.append([features[c] for c in cols])
            rows.append(
                dict(
                    id=key,
                    sentence=j + 1,
                    text=full,
                    start=a,
                    end=b,
                    check=checks_for(full, listing),
                    tie=hid(f"tie-{key}:{j}"),
                )
            )
    if not rows:
        raise ValueError("No sentences")
    risk = model.predict(np.asarray(vectors), num_threads=1)
    for r, v in zip(rows, risk, strict=True):
        r["risk_score"] = float(v)
    rows.sort(key=lambda t: (-t["risk_score"], t["tie"]))
    for r in rows[:budget]:
        del r["tie"]
        r["risk_score"] = round(r["risk_score"], 6)
        yield r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="public-schema JSONL or - for stdin")
    parser.add_argument("--budget", type=int, default=5)
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    m = lgb.Booster(model_file=str(Path(__file__).parent / "models" / "listing_ternary.txt"))
    handle = open(args.input, encoding="utf-8") if args.input != "-" else sys.stdin
    try:
        for record in run(handle, m, args.budget):
            print(json.dumps(record, ensure_ascii=False))
    finally:
        if handle is not sys.stdin:
            handle.close()


if __name__ == "__main__":
    main()
