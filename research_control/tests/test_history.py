"""Verify the real roles' portable decisions and independently redo approved measurements."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from research_control.policy import Refused, read
from research_control.receipt import replay

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "research_control/examples"
RECEIPT = EXAMPLES / "decisions.json"
HEAD = "15524a9fa8e2822181772910be03ffe7bbc22de19c5eca27e2750b7cff5b4354"


class HistoryTests(unittest.TestCase):
    def test_signed_history_and_actual_numbers(self):
        journal = replay(ROOT, RECEIPT, HEAD)
        self.assertEqual(journal.plan, read(EXAMPLES / "history.json"))
        self.assertEqual(journal.states["batch"]["history"], [])
        self.assertEqual(journal.decisions[0]["review"]["batch"]["decision"], "reject")
        self.assertEqual(set(journal.leases), {"loop", "draft"})
        with tempfile.TemporaryDirectory(dir=ROOT / ".control") as folder:
            for topic in ["loop", "draft"]:
                s = journal.states[topic]
                self.assertEqual((s["stage"], s["status"]), ("pilot", "stopped"))
                output = Path(folder) / (topic + ".json")
                subprocess.run(
                    [sys.executable, str(EXAMPLES / "history.py"), topic],
                    env=dict(
                        os.environ, CONTROL_STAGE="pilot", CONTROL_RESULT=str(output)
                    ),
                    cwd=ROOT,
                    timeout=10,
                    check=True,
                )
                self.assertEqual(s["history"][0]["result"], read(output))

    def test_modified_final_event_fails_trusted_head(self):
        data = read(RECEIPT)
        data["events"][-1]["data"]["loop"]["result"]["candidate"] = 0
        from research_control.policy import digest

        data["head"] = digest(data["events"][-1])
        (ROOT / ".control").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".control") as folder:
            path = Path(folder) / "fabricated.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(Refused, "trusted"):
                replay(ROOT, path, HEAD)
