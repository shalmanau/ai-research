"""Run from the root of the research repository. No third-party packages."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .journal import Journal
from .receipt import export, replay
from .policy import ROLES, identifier, read, require, validate, pins
from .runner import advance, audit, start
from .votes import new_key, respond


def show(j):
    remaining = max(0, int(j.deadline - time.time()))
    if j.phase == "done":
        print(f"done | {len(j.decisions)} decisions | {j.head}")
    else:
        print(f"{j.phase} | round {j.round} | {remaining}s left | {j.head}")
    for k, s in j.states.items():
        print(f"  {k}  {s['stage']}  {s['status']}  {s['reason']}")
    if j.phase in ROLES:
        print(j.request_path())


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    for name in (
        "start",
        "validate",
        "advance",
        "status",
        "audit",
        "stop",
        "keygen",
        "vote",
        "export",
        "replay",
    ):
        command = commands.add_parser(name)
        if name in ("start", "advance", "status", "audit", "stop", "export"):
            command.add_argument("name")
        if name in ("start", "validate"):
            command.add_argument("plan", type=Path)
        if name in ("replay", "export"):
            command.add_argument("receipt", type=Path)
        if name == "replay":
            command.add_argument(
                "--head", help="Compare to an independently recorded digest"
            )
        if name == "start":
            for role in ROLES:
                command.add_argument(
                    "--" + role, type=Path, required=True, help="Public key"
                )
        if name in ("status", "audit"):
            command.add_argument("--json", action="store_true")
        if name == "vote":
            command.add_argument("packet", type=Path)
            command.add_argument(
                "items", type=Path, help="JSON object keyed by topic id"
            )
        if name in ("vote", "keygen"):
            command.add_argument("--key", required=True, type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    if args.cmd == "keygen":
        require(
            (root / ".control" / "keys") in args.key.resolve().parents,
            "Store local role keys within .control/keys/",
        )
        new_key(args.key)
        return
    if args.cmd == "vote":
        respond(args.packet, read(args.items), args.key)
        print("Signed", args.packet.with_suffix(".vote"))
        return
    if args.cmd == "validate":
        print(json.dumps(pins(root, validate(read(args.plan))), indent=2))
        return
    if args.cmd == "replay":
        show(replay(root, args.receipt, args.head))
        return
    home = root / ".control" / "runs" / identifier(args.name)
    if args.cmd == "start":
        j = start(root, home, read(args.plan), args.reviewer, args.director)
    elif args.cmd == "export":
        j = export(root, home, args.receipt)
    elif args.cmd == "advance":
        j = advance(root, home)
    elif args.cmd == "stop":
        (home / "STOP").touch()
        try:
            j = advance(root, home)
        except BlockingIOError:
            print(
                "Stop requested. Running watchdogs will terminate their process groups."
            )
            return
    else:
        j = audit(root, home) if args.cmd == "audit" else Journal(home)
        require(j.phase != "start", "Unknown campaign")
        if args.json:
            print(json.dumps(j.summary(), indent=2, ensure_ascii=False))
            return
    show(j)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        print("Control refused:", exc, file=sys.stderr)
        sys.exit(2)
