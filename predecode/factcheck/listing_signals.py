"""Small transparent attribute linker for English business descriptions.

States are +1 (yes), -1 (no) and 0 (missing or unrecognized). A mention is
+1 (asserted), -1 (explicitly denied) or 0 (the writer states uncertainty).
The model only sees aggregate alignment counts, not business or generator IDs.
"""

import json
import re
from collections import Counter
from corpus import words, hid

AMBIENCE = ("divey", "hipster", "casual", "touristy", "trendy", "intimate", "romantic", "classy", "upscale")
PARKING = ("garage", "street", "validated", "lot", "valet")
DIRECT = {
    "reservations": "RestaurantsReservations",
    "outdoor": "OutdoorSeating",
    "takeout": "RestaurantsTakeOut",
    "groups": "RestaurantsGoodForGroups",
    "music": "Music",
}
PATS = {
    "wifi": r"\b(?:wi[\s\-‐‑]?fi|wireless internet|wireless access|wireless connectivity)\b",
    "reservations": r"\b(?:reservations?|reserv(?:e|ing) (?:a |your )?table|book(?:ing)? (?:a |your )?table|bookings?)\b",
    "outdoor": r"\b(?:outdoor(?:s| seating| dining| patio| tables)?|patio|al fresco|outside (?:tables|seating|dining)|sit outside)\b",
    "takeout": r"\b(?:take[\s-]?(?:out|away)|carry[\s-]?out|food to go|to[ -]go orders?)\b",
    "groups": r"\b(?:groups?|large parties|group[ -]friendly|larger parties)\b",
    "music": r"\b(?:music|dj|karaoke|jukebox|live bands?)\b",
    "parking": r"\b(?:parking|park your car)\b",
    "garage": r"\bgarage(?:s)?\b",
    "street": r"\b(?:on[ -]street|street|roadside)\b",
    "validated": r"\b(?:validated|validates?|validation)\b",
    "lot": r"\b(?:lots?|private lot)\b",
    "valet": r"\bvalet\b",
    **{k: rf"\b{k}\b" for k in AMBIENCE},
}
PATS["divey"] = r"\b(?:divey|dive bar)\b"
PATS["touristy"] = r"\b(?:touristy|tourist-friendly)\b"
RX = {k: re.compile(v, re.I) for k, v in PATS.items()}
KEYS = tuple(RX)
BOUNDARY = re.compile(
    r"[.;!?]|\b(?:but|although|however|whereas|while|yet|instead|despite|though|and (?:it|they|the restaurant))\b",
    re.I,
)
HEDGE = re.compile(
    r"\b(?:unknown|unspecified|unclear|unreported|unconfirmed|uncertain|whether|not (?:explicitly )?(?:clear|known|provided in the|specified|listed|mentioned|indicated|stated|disclosed|provided in|available in the data)|no (?:specific |further )?(?:information|mention|details|indication|data)|(?:information|details|data) (?:is |are )?(?:missing|unavailable|not (?:provided|available))|lack of information|contact .{0,26}confirm)\b",
    re.I,
)
BEFORE = re.compile(
    r"(?:\b(?:no|never|not|without|neither|nor|lacks?|lacking|unavailable|cannot)|n['’]t)\b(?! only)(?:[\s,:-]+[\w'’]+){0,7}[\s,:-]*$",
    re.I,
)
AFTER = re.compile(
    r"^[\s,:-]*(?:(?:is|are|seems|was|were|can be|will be|has been|does|do)\s+)?(?:not\b|unavailable\b|absent\b|isn['’]t|aren['’]t|doesn['’]t)",
    re.I,
)
TIME = re.compile(
    r"\b(?:hours?|open|closed?|weekends?|weekdays?|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.I,
)
RATING = re.compile(r"\b(?:stars?|rating|rated|score)\b", re.I)


def state(v):
    if v is True:
        return 1
    if v is False:
        return -1
    return 0


def statuses(attributes):
    val = {k: state(attributes.get(v)) for k, v in DIRECT.items()}
    w = attributes.get("WiFi")
    val["wifi"] = 1 if w in ("free", "paid", True) else -1 if w in ("no", False) else 0
    par = attributes.get("BusinessParking")
    ps = {k: state(par.get(k)) if isinstance(par, dict) else 0 for k in PARKING}
    val["parking"] = (
        1 if any(v == 1 for v in ps.values()) else -1 if all(v == -1 for v in ps.values()) else state(par)
    )
    val.update(ps)
    amb = attributes.get("Ambience")
    val.update({k: state(amb.get(k)) if isinstance(amb, dict) else 0 for k in AMBIENCE})
    return val


def mentions(sentence):
    found = {}
    for clause in BOUNDARY.split(sentence):
        raw = {k: pat.search(clause) for k, pat in RX.items()}
        if not raw["parking"]:
            for kind in ("street", "lot", "validated", "garage"):
                raw[kind] = None
        elif any(raw[k] for k in PARKING):
            raw["parking"] = None
        unknown = bool(HEDGE.search(clause))
        for kind, m in raw.items():
            if m is None:
                continue
            negative = bool(BEFORE.search(clause[: m.start()]) or AFTER.search(clause[m.end() :]))
            status = 0 if unknown else -1 if negative else 1
            if kind not in found or status != 0:
                found[kind] = status
    return found


def align(claims, states, review, mode="ternary"):
    counts = Counter()
    for kind, claim in claims.items():
        if claim == 0:
            continue
        truth = states[kind]
        if mode == "binary" and truth == 0:
            truth = -1
        relation = "unknown" if truth == 0 else "support" if truth == claim else "conflict"
        counts[relation] += 1
        counts[relation + ("_positive" if claim > 0 else "_negative")] += 1
        if kind in review:
            counts[relation + "_review"] += 1
    return {
        f"{mode}_{key}{extra}": counts[key + extra]
        for key in ("unknown", "support", "conflict")
        for extra in ("", "_positive", "_negative", "_review")
    }


class Listing:
    def __init__(self, src, nonce):
        self.src = src
        self.states = statuses(src.get("attributes") or {})
        shift = 1 + hid("offset-" + str(nonce)) % (len(KEYS) - 1)
        self.rotated = {k: self.states[KEYS[(i + shift) % len(KEYS)]] for i, k in enumerate(KEYS)}
        reviews = " ".join(
            str(r.get("review_text") or "") for r in src.get("review_info", []) if isinstance(r, dict)
        )
        self.review_mentions = mentions(reviews)
        self.review_words = set(words(reviews))
        self.context = set(words(json.dumps(src, ensure_ascii=False)))
        self.constants = {
            "days": len(src.get("hours") or {}),
            "n_reviews": len(src.get("review_info") or []),
            "n_absent": sum(v == -1 for v in self.states.values()),
            "n_unreported": sum(v == 0 for v in self.states.values()),
            "n_positive": sum(v == 1 for v in self.states.values()),
        }
        self.constants.update({"field_" + k: self.states[k] for k in KEYS})

    def scan(self, text, i, n):
        tok = words(text)
        terms = set(tok)
        mm = mentions(text)
        base = {
            **self.constants,
            "length": len(tok),
            "n_sentences": n,
            "position": i / max(1, n - 1),
            "digits": sum(any(c.isdigit() for c in w) for w in tok),
            "hours_topic": int(bool(TIME.search(text))),
            "rating_topic": int(bool(RATING.search(text))),
            "uncovered": len(terms - self.context) / max(len(terms), 1),
            "unreviewed": len(terms - self.review_words) / max(len(terms), 1),
            "n_mentions": len(mm),
            "n_negative_claims": sum(v < 0 for v in mm.values()),
            "n_positive_claims": sum(v > 0 for v in mm.values()),
            "n_hedged": sum(v == 0 for v in mm.values()),
            "hedge": int(bool(HEDGE.search(text))),
            "review_match": sum(k in self.review_mentions for k in mm),
        }
        base.update({"claim_" + k: mm.get(k, 0) for k in KEYS})
        for mode, states in [("binary", self.states), ("ternary", self.states), ("permuted", self.rotated)]:
            base.update(align(mm, states, self.review_mentions, mode))
        return base
