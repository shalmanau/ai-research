"""Pure rules shared by the live controller and offline journal replay."""

import hashlib
import json
import math
import re
from pathlib import Path

STAGES = ("pilot", "scale", "replicate")
ROLES = ("reviewer", "director")
MAX_REVIEW = 1800


class Refused(ValueError):
    """Invalid or insufficient evidence. Never implies permission to proceed."""


def require(condition, message):
    if not condition:
        raise Refused(message)


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def read(path, limit=1_000_000):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "Duplicate JSON keys")
        return d

    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= limit,
        f"Invalid file: {path}",
    )
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def fields(obj, names):
    need = set(names.split()) if isinstance(names, str) else set(names)
    require(
        isinstance(obj, dict) and set(obj) == need, f"Expected keys: {sorted(need)}"
    )


def written(value, name):
    require(
        isinstance(value, str) and 8 <= len(value.strip()) <= 4000, f"Explain {name}"
    )


def number(x):
    return type(x) in (float, int) and abs(x) < 1e100 and math.isfinite(x)


def integer(x, name):
    require(type(x) is int and 0 < x <= 2**31, f"Invalid positive integer: {name}")


def identifier(name):
    require(
        isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,62}", name),
        "Invalid identifier",
    )
    return name


def project_file(root, name):
    require(
        isinstance(name, str) and name and not name.startswith("-"),
        "Invalid project file",
    )
    p = Path(name)
    require(
        not p.is_absolute()
        and ".." not in p.parts
        and all(not x.startswith(".") for x in p.parts),
        "Expected non-hidden project-relative file",
    )
    full = root / p
    require(
        full.resolve() == full and full.is_file(),
        f"Missing or linked project file: {name}",
    )
    return full


def validate(plan):
    fields(plan, "objective wall_seconds review_seconds parallel topics")
    written(plan["objective"], "objective")
    for key in ["wall_seconds", "review_seconds", "parallel"]:
        integer(plan[key], key)
    require(
        plan["review_seconds"] <= MAX_REVIEW,
        "Review required at least every 1800 seconds",
    )
    require(
        isinstance(plan["topics"], list) and len(plan["topics"]) >= 2,
        "Compare at least two topics",
    )
    seen = set()
    for t in plan["topics"]:
        fields(
            t,
            "id hypothesis capability baseline prior_art falsifier metric direction min_gain max_cost_ratio inputs stages",
        )
        name = identifier(t["id"])
        require(name not in seen, "Duplicate topic")
        seen.add(name)
        for key in (
            "hypothesis",
            "capability",
            "baseline",
            "prior_art",
            "falsifier",
            "metric",
        ):
            written(t[key], key)
        require(t["direction"] in ("max", "min"), "Invalid metric direction")
        require(number(t["min_gain"]) and t["min_gain"] >= 0, "Invalid minimum gain")
        require(
            number(t["max_cost_ratio"]) and t["max_cost_ratio"] > 0,
            "Invalid cost limit",
        )
        require(
            isinstance(t["inputs"], list)
            and all(isinstance(s, str) for s in t["inputs"]),
            "Invalid inputs",
        )
        fields(t["stages"], STAGES)
        samples = set()
        for stage, spec in t["stages"].items():
            fields(spec, "seconds argv sample")
            integer(spec["seconds"], "stage seconds")
            if stage == "pilot":
                require(
                    spec["seconds"] <= MAX_REVIEW, "Pilot exceeds one review period"
                )
            written(spec["sample"], "sample")
            samples.add(spec["sample"].strip().casefold())
            argv = spec["argv"]
            require(
                isinstance(argv, list)
                and argv
                and all(isinstance(s, str) and "\0" not in s for s in argv)
                and argv[0].endswith(".py"),
                "Expected Python script and arguments",
            )
        require(
            len(samples) == 3, "Describe separate pilot, scale and replication samples"
        )
    return plan


def pins(root, plan):
    names = set()
    for t in plan["topics"]:
        names.update(t["inputs"])
        names.update(s["argv"][0] for s in t["stages"].values())
    result = {}
    for name in sorted(names):
        with project_file(root, name).open("rb") as f:
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def measure(topic, r, previous):
    fields(r, "status candidate baseline cost baseline_cost n evidence next_test")
    require(r["status"] in ("complete", "checkpoint"), "Invalid result status")
    for key in ("candidate", "baseline", "cost", "baseline_cost"):
        require(number(r[key]), f"Invalid measurement: {key}")
    require(r["cost"] > 0 and r["baseline_cost"] > 0, "Cost must be positive")
    integer(r["n"], "sample size")
    for k in ("evidence", "next_test"):
        written(r[k], k)
    if previous:
        require(r["n"] > previous["n"], "Checkpoint did not add observations")
    sign = 1 if topic["direction"] == "max" else -1
    gain = sign * (r["candidate"] - r["baseline"])
    ratio = r["cost"] / r["baseline_cost"]
    require(math.isfinite(ratio), "Invalid cost ratio")
    # Pilot selection is deliberately strict. A quality tie requires measured cost savings.
    if r["status"] == "checkpoint":
        return "review"
    if gain < topic["min_gain"] or (gain == 0 and ratio >= 1):
        return f"gain {gain:.6g} insufficient (min {topic['min_gain']}, ties require cost savings)"
    if ratio > topic["max_cost_ratio"]:
        return f"cost ratio {ratio:.6g} exceeds {topic['max_cost_ratio']}"
    return "pass"


def initial(plan):
    return {
        t["id"]: dict(stage="pilot", spent=0, history=[], status="open", reason="")
        for t in plan["topics"]
    }


def active(states):
    return {k: v for k, v in states.items() if v["status"] == "open"}


def review_verdict(states, items):
    fields(items, active(states))
    for k, row in items.items():
        fields(row, "impact decision reason challenge")
        require(
            row["impact"] in ("capability", "mechanism", "engineering", "unclear"),
            "Missing classification",
        )
        require(row["decision"] in ("allow", "reject"), "Invalid review")
        if row["decision"] == "allow":
            require(
                row["impact"] in ("capability", "mechanism"),
                "Engineering alone cannot qualify",
            )
        written(row["reason"], "relevance to objective")
        written(row["challenge"], "strongest objection")


def allocation(plan, states, reviews, items):
    fields(items, active(states))
    launches = []
    for k, row in items.items():
        fields(row, "action reason alternative")
        written(row["reason"], "why now")
        written(row["alternative"], "opportunity cost")
        action = row["action"]
        require(action in ("run", "stop", "defer", "accept"), "Unknown action")
        if reviews[k]["decision"] == "reject":
            require(action == "stop", f"Reviewer veto: {k}")
        if action in ("run", "accept"):
            require(
                (action == "accept") == (states[k]["stage"] == "final"),
                "Missing independent replication or already done",
            )
        if action == "run":
            launches.append(k)
    require(len(launches) <= plan["parallel"], "Parallel limit")
    require(
        launches or not any(v["action"] == "defer" for v in items.values()),
        "Cannot defer without funding another topic",
    )
    return sorted(launches)
