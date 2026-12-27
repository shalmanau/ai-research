"""Portable decisions and results. Neither private keys nor worker logs are exported."""

import json
from pathlib import Path
import tempfile

from .journal import Journal
from .policy import fields, pins, read, require
from .runner import audit, lock


def export(root, home, target):
    with lock(home):
        j = audit(root, home)
        require(j.phase == "done", "Export requires a closed campaign")
        data = {
            "head": j.head,
            "events": [
                read(p, 16_000_000) for p in sorted((home / "events").glob("*.json"))
            ],
        }
        with target.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        return j


def replay(root, path, expected=None):
    data = read(path, 64_000_000)
    fields(data, "head events")
    folder = root / ".control"
    folder.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        j = Journal(Path(scratch))
        for event in data["events"]:
            j.apply(event)
        require(
            j.phase == "done" and data["head"] == j.head, "Incomplete or edited receipt"
        )
        require(
            expected is None or expected == j.head,
            "Does not match trusted journal head",
        )
        require(
            pins(root, j.plan) == j.start["sources"],
            "Replayed against different inputs",
        )
        return j
