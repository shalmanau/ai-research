"""Read English business descriptions locally and list source fields to check."""

import argparse
import json
from pathlib import Path
import sys
from corpus import segment, hid
from listing_signals import Listing, mentions, DIRECT, PARKING, AMBIENCE

FIELDS = {
    **DIRECT,
    "wifi": "WiFi",
    "parking": "BusinessParking",
    **{k: "BusinessParking." + k for k in PARKING},
    **{k: "Ambience." + k for k in AMBIENCE},
}


def missing_reason(src, field):
    value = src.get("attributes") or {}
    for part in field.split("."):
        if not isinstance(value, dict):
            return "unrecognized"
        if part not in value:
            return "absent"
        value = value[part]
        if value is None:
            return "null"
    return "partial" if isinstance(value, dict) else "unrecognized"


def checks_for(text, listing, missing_only=False):
    issues = []
    for kind, claim in mentions(text).items():
        state = listing.states[kind]
        if claim == 0 or claim == state or (missing_only and state != 0):
            continue
        key = FIELDS[kind]
        reason = "расхождение с карточкой"
        status = "conflict"
        if state == 0:
            status = missing_reason(listing.src, key)
            reason = {
                "absent": "поле отсутствует, уточнить",
                "null": "поле пустое, уточнить",
                "partial": "недостаточно сведений в составном поле",
                "unrecognized": "не удалось распознать формат поля, проверить вручную",
            }[status]
        issues.append(
            dict(
                field="attributes." + key,
                assertion="да" if claim > 0 else "нет",
                recorded={0: "нет сведений", -1: "нет", 1: "да"}[state],
                status=status,
                reason=reason,
                mentioned_in_customer_reviews=kind in listing.review_mentions,
            )
        )
    return issues


def records(lines):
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
        text = row["answer"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("answer must be a non-empty English description")
        yield key, Listing(info, key), text


def sentences(lines, missing_only=False):
    for key, listing, text in records(lines):
        spans = segment(text)
        for j, (a, b) in enumerate(spans):
            full = text[a:b]
            issues = checks_for(full, listing, missing_only)
            if missing_only and not issues:
                continue
            yield listing, len(spans), dict(
                id=key,
                sentence=j + 1,
                text=full,
                start=a,
                end=b,
                check=issues,
            )


def missing(lines, without_review=False):
    """Emit unknown-field warnings once, in input order. No ranking or fitting."""
    for _, _, row in sentences(lines, missing_only=True):
        if without_review:
            row["check"] = [issue for issue in row["check"] if not issue["mentioned_in_customer_reviews"]]
        if row["check"]:
            yield row


def run(lines, model, budget):
    import numpy as np

    cols = model.feature_name()
    rows = []
    vectors = []
    for listing, n, row in sentences(lines):
        j = row["sentence"] - 1
        features = listing.scan(row["text"], j, n)
        vectors.append([features[c] for c in cols])
        row["tie"] = hid(f"tie-{row['id']}:{j}")
        rows.append(row)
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
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--budget", type=int, default=5, help="rank by model score and take N sentences")
    choice.add_argument(
        "--missing", action="store_true", help="all unknown-field warnings, no model required"
    )
    choice.add_argument(
        "--missing-unmentioned",
        action="store_true",
        help="unknown fields whose topic also has no match in supplied reviews",
    )
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    handle = open(args.input, encoding="utf-8") if args.input != "-" else sys.stdin
    try:
        if args.missing or args.missing_unmentioned:
            output = missing(handle, without_review=args.missing_unmentioned)
        else:
            import lightgbm as lgb

            m = lgb.Booster(model_file=str(Path(__file__).parent / "models" / "listing_ternary.txt"))
            output = run(handle, m, args.budget)
        for record in output:
            print(json.dumps(record, ensure_ascii=False))
    finally:
        if handle is not sys.stdin:
            handle.close()


if __name__ == "__main__":
    main()
