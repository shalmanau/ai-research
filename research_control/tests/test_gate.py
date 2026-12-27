"""Real OpenSSH signatures and real subprocesses, no network."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import time
import unittest

from research_control.journal import Journal
from research_control.policy import Refused, active, read, validate
from research_control.runner import advance, audit, start
from research_control.votes import new_key, respond

ROOT = Path(__file__).resolve().parents[2]

WORKER = r"""
import json,os,sys,subprocess,time
from pathlib import Path
dest=Path(os.environ["CONTROL_RESULT"])
topic=os.environ["CONTROL_TOPIC"]
mode=sys.argv[1]
turn=int(os.environ["CONTROL_ROUND"])
Path(topic+".started").touch()
if mode=="fail":
    sys.exit(1)
if mode=="invalid":
    dest.write_text('{"n":NaN}')
    sys.exit()
if mode=="hang":
    proc=subprocess.Popen([sys.executable,"-c","import time;time.sleep(2);open('leaked','w').close()"])
    Path(topic+".pid").write_text(str(proc.pid))
    time.sleep(20)
if mode=="parallel":
    deadline=time.monotonic()+2
    while not all(Path(x+".started").exists() for x in ("a","b")):
        if time.monotonic()>deadline:sys.exit(1)
        time.sleep(0.01)
partial = mode in ("checkpoint","stale","retry") and (turn==1 or mode=="stale")
payload=dict(n=1 if mode=="stale" else turn,status="checkpoint" if partial else "complete",
    candidate=8 if mode=="weak" else 12,baseline=10,cost=2 if mode=="cost" else 1,baseline_cost=1,
    evidence="Run on an independent split",next_test="Reproduce on a second corpus")
dest.write_text(json.dumps(payload))
if mode=="checkpoint" and turn==1 or mode=="incomplete":
    time.sleep(10)
"""


def reviewer(impact="capability", decision="allow"):
    return dict(
        impact=impact,
        decision=decision,
        reason="A transferable result",
        challenge="Compare to the full budget",
    )


def director(action="run"):
    return dict(
        action=action,
        reason="Confirm whether it transfers",
        alternative="Compare with alternate project",
    )


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = ROOT / ".control"
        scratch.mkdir(exist_ok=True)
        cls.keys = tempfile.TemporaryDirectory(dir=scratch)
        cls.key = {r: Path(cls.keys.name) / r for r in ("reviewer", "director")}
        for path in cls.key.values():
            new_key(path)

    @classmethod
    def tearDownClass(cls):
        cls.keys.cleanup()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".control")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root / "run"
        self.worker = self.root / "trial.py"
        self.worker.write_text(WORKER)
        (self.root / "dataset").write_text("held-out")
        self.plan = read(ROOT / "research_control/examples/history.json")
        self.plan["topics"] = self.plan["topics"][:2]
        for key, t in zip("ab", self.plan["topics"]):
            t.update(
                id=key,
                inputs=["dataset"],
                direction="max",
                min_gain=1,
                max_cost_ratio=1,
            )
            for spec in t["stages"].values():
                spec.update(argv=["trial.py", "pass"], seconds=10)

    def launch(self, a="pass", b="pass"):
        for t, mode in zip(self.plan["topics"], [a, b]):
            t["stages"]["pilot"]["argv"][1] = mode
        return start(
            self.root,
            self.home,
            self.plan,
            *(Path(str(p) + ".pub") for p in self.key.values())
        )

    def vote(self, **changes):
        j = Journal(self.home)
        default = reviewer if j.phase == "reviewer" else director
        items = {k: default() for k in active(j.states)}
        items.update(changes)
        respond(j.request_path(), items, self.key[j.phase])

    def step(self, **changes):
        self.vote(**changes)
        return advance(self.root, self.home)

    def wave(self, **actions):
        self.step()
        return self.step(**{k: director(v) for k, v in actions.items()})

    def test_require_two_fresh_signatures_every_stage_and_final(self):
        self.launch()
        for phase in ["scale", "replicate", "final"]:
            self.assertEqual(self.wave().states["a"]["stage"], phase)
        final = self.wave(a="accept", b="stop")
        self.assertEqual(final.phase, "done")
        self.assertEqual(final.states["a"]["status"], "accepted")
        self.assertEqual(len(final.states["a"]["history"]), 3)
        self.assertEqual(audit(self.root, self.home).head, final.head)
        self.assertEqual(advance(self.root, self.home).head, final.head)
        (self.home / "jobs/a/pilot/1/result.json").write_text("{}")
        with self.assertRaises(Refused):
            audit(self.root, self.home)

    def test_no_launch_on_missing_or_cross_role_vote(self):
        j = self.launch()
        self.assertEqual(advance(self.root, self.home).head, j.head)
        with self.assertRaisesRegex(Refused, "signature"):
            respond(
                j.request_path(), dict(a=reviewer(), b=reviewer()), self.key["director"]
            )
        self.assertEqual(self.step().phase, "director")
        self.assertFalse((self.home / "jobs").exists())

    def test_distinct_identities(self):
        pub = Path(str(self.key["director"]) + ".pub")
        with self.assertRaisesRegex(Refused, "different keys"):
            start(self.root, self.home, self.plan, pub, pub)

    def test_reviewer_veto_wins(self):
        self.launch()
        self.step(a=reviewer("engineering", "reject"))
        with self.assertRaisesRegex(Refused, "veto"):
            self.step()
        self.assertFalse((self.home / "jobs").exists())

    def test_engineering_alone_is_ineligible(self):
        self.launch()
        with self.assertRaisesRegex(Refused, "Engineering"):
            self.step(a=reviewer("engineering"))

    def test_director_can_stop_and_reassign(self):
        self.plan["parallel"] = 1
        self.launch()
        first = self.wave(b="defer")
        self.assertFalse((self.root / "b.started").exists())
        self.assertEqual(first.states["a"]["stage"], "scale")
        second = self.wave(a="stop")
        self.assertEqual(second.states["a"]["status"], "stopped")
        self.assertEqual(second.states["b"]["stage"], "scale")

    def test_parallel_limit(self):
        self.plan["parallel"] = 1
        self.launch()
        with self.assertRaisesRegex(Refused, "Parallel"):
            self.wave()

    def test_parallel_workers_actually_overlap(self):
        self.launch("parallel", "parallel")
        j = self.wave()
        self.assertTrue(all(x["stage"] == "scale" for x in j.states.values()))

    def test_no_early_accept(self):
        self.launch()
        with self.assertRaisesRegex(Refused, "replication"):
            self.wave(a="accept")

    def test_cost_and_effect_are_hard_gates(self):
        self.launch("weak", "cost")
        j = self.wave()
        self.assertEqual(j.phase, "done")
        self.assertIn("gain", j.states["a"]["reason"])
        self.assertIn("cost ratio", j.states["b"]["reason"])

    def test_invalid_result_and_crash(self):
        self.launch("invalid", "fail")
        j = self.wave()
        self.assertEqual(j.phase, "done")
        self.assertTrue(all(x["status"] == "stopped" for x in j.states.values()))

    def test_changed_script_never_starts(self):
        self.launch()
        self.step()
        self.worker.write_text("raise RuntimeError('replacement')")
        with self.assertRaisesRegex(Refused, "changed"):
            self.step()
        self.assertFalse((self.home / "jobs").exists())

    def test_changed_data_never_starts(self):
        self.launch()
        (self.root / "dataset").write_text("training examples")
        with self.assertRaisesRegex(Refused, "changed"):
            self.wave()

    def test_replay_old_signed_vote(self):
        j = self.launch()
        old = j.request_path().with_suffix(".vote")
        fresh = self.wave().request_path().with_suffix(".vote")
        fresh.write_bytes(old.read_bytes())
        with self.assertRaisesRegex(Refused, "stale"):
            advance(self.root, self.home)

    def test_tampered_initial_plan_detected(self):
        self.launch()
        self.wave()
        p = self.home / "events/000000.json"
        event = read(p)
        event["data"]["plan"]["objective"] = "Misleading change after review"
        p.write_text(json.dumps(event))
        with self.assertRaisesRegex(Refused, "history"):
            Journal(self.home)

    def test_checkpoint_must_improve_sample_count(self):
        self.launch("stale", "retry")
        j = self.wave()
        self.assertEqual(j.phase, "reviewer")
        j = self.wave()
        self.assertEqual(j.states["a"]["status"], "stopped")
        self.assertEqual(j.states["b"]["stage"], "scale")

    def test_timeout_requires_progress_and_new_vote(self):
        self.plan["review_seconds"] = 1
        self.launch("checkpoint", "incomplete")
        j = self.wave()
        self.assertEqual(j.phase, "reviewer")
        self.assertEqual(j.states["a"]["stage"], "pilot")
        self.assertEqual(j.states["a"]["history"][0]["code"], 124)
        self.assertEqual(j.states["b"]["status"], "stopped")
        self.assertEqual(advance(self.root, self.home).head, j.head)
        j = self.wave()
        self.assertEqual(j.states["a"]["stage"], "scale")

    def test_no_extension_at_stage_deadline(self):
        self.plan["topics"][0]["stages"]["pilot"]["seconds"] = 1
        self.launch("checkpoint")
        j = self.wave(b="stop")
        self.assertEqual(j.phase, "done")
        self.assertIn("Stage exhausted", j.states["a"]["reason"])

    def test_cancel_during_execution_and_kill_grandchild(self):
        self.launch("hang")
        self.step()
        self.vote(b=director("stop"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(advance, self.root, self.home)
            deadline = time.monotonic() + 4
            while not (self.root / "a.pid").exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue((self.root / "a.pid").exists())
            with self.assertRaises(BlockingIOError):
                advance(self.root, self.home)
            (self.home / "STOP").touch()
            self.assertEqual(future.result(timeout=3).phase, "done")
        time.sleep(2.1)
        self.assertFalse((self.root / "leaked").exists())

    def test_invalid_plans(self):
        for key, value in [
            ("review_seconds", 1801),
            ("parallel", True),
            ("wall_seconds", 0),
        ]:
            with self.subTest(key=key), self.assertRaises(Refused):
                validate({**self.plan, key: value})
        self.plan["topics"][0]["min_gain"] = float("nan")
        with self.assertRaises(Refused):
            validate(self.plan)

    def test_review_expiry_never_starts_workers(self):
        from unittest.mock import patch

        j = self.launch()
        self.vote()
        with patch("time.time", return_value=j.opened + 1801):
            final = advance(self.root, self.home)
        self.assertEqual(final.phase, "done")
        self.assertFalse((self.home / "jobs").exists())

    def test_campaign_deadline_includes_review(self):
        from unittest.mock import patch

        self.plan["wall_seconds"] = 10
        j = self.launch()
        self.step()
        self.vote()
        with patch("time.time", return_value=j.deadline):
            final = advance(self.root, self.home)
        self.assertEqual(final.phase, "done")
        self.assertFalse((self.home / "jobs").exists())

    def test_new_results_must_match_previous_record(self):
        self.launch()
        self.wave()
        (self.home / "jobs/a/pilot/1/result.json").write_text("{}")
        with self.assertRaisesRegex(Refused, "Evidence mismatch"):
            self.wave()
        self.assertFalse((self.home / "jobs/a/scale").exists())

    def test_controller_death_stops_group_and_prevents_relaunch(self):
        import subprocess, sys

        self.launch("hang")
        self.step()
        self.vote(b=director("stop"))
        command = "from research_control.runner import advance; from pathlib import Path; import sys; root=Path(sys.argv[1]); advance(root,root/'run')"
        with subprocess.Popen(
            [sys.executable, "-c", command, str(self.root)], cwd=ROOT
        ) as p:
            try:
                deadline = time.monotonic() + 5
                while (
                    not (self.root / "a.pid").exists() and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                self.assertTrue((self.root / "a.pid").exists())
            finally:
                p.kill()
                p.wait()
        final = advance(self.root, self.home)
        self.assertEqual(final.phase, "done")
        self.assertIn("Interrupted", final.states["a"]["reason"])
        time.sleep(2.1)
        self.assertFalse((self.root / "leaked").exists())
