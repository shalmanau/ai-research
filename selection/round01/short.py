"""A matched second panel, retaining only the hypothesis part of each frozen card."""

import json
from pathlib import Path
import secrets
import sys
import shutil
import audit
from seal import sha, need
from prepare import ROOT, sheets

BASE = ROOT / "sensitivity"


def stripped():
    for meta, text in sheets():
        blocks = text.strip().split("\n\n")
        need(
            len(blocks) == 50 and all(len(b.splitlines()) == 3 for b in blocks),
            "card format",
        )
        text = "".join("\n".join(b.splitlines()[:2]) + "\n\n" for b in blocks)
        yield {
            **meta,
            "judge": "K" + meta["judge"][1:],
            "hash": sha(text.encode()),
        }, text


def frozen():
    registration = json.loads((BASE / "lock.json").read_text())
    for (meta, text), record in zip(stripped(), registration, strict=True):
        need(
            record["judge"] == meta["judge"] and record["hash"] == meta["hash"],
            "Unexpected change",
        )
        yield {**meta, "box": record["box"]}, text


def make():
    records = []
    for meta, text in stripped():
        box = "panel_" + secrets.token_hex(4)
        p = Path("/workspace") / box
        p.mkdir(mode=0o700)
        for f in ("question.txt", "seal.py"):
            shutil.copyfile(ROOT / f, p / f)
        (p / "sheet.txt").write_text(text)
        records.append(dict(judge=meta["judge"], box=box, hash=meta["hash"]))
        print(meta["judge"], box)
    with (BASE / "lock.json").open("x") as f:
        json.dump(records, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--freeze"]:
        make()
    else:
        audit.save(audit.calc(BASE, frozen), BASE)
