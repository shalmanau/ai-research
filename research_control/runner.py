"""Admission, cancellation, local process leases and the operator interface."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from .journal import Journal
from .policy import ROLES, digest, encode, pins, read, require, validate
from .votes import public_key, check_keys


@contextmanager
def lock(home):
    with (home / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def start(root, home, plan, reviewer, director):
    validate(plan)
    keys = {
        r: public_key(path.read_text()) for r, path in zip(ROLES, (reviewer, director))
    }
    check_keys(keys)
    sources = pins(root, plan)
    home.mkdir(mode=0o700, parents=True, exist_ok=False)
    (home / "events").mkdir()
    with lock(home):
        j = Journal(home)
        j.record(
            "start",
            dict(session=uuid.uuid4().hex, plan=plan, keys=keys, sources=sources),
        )
        j.issue()
        return j


def result(directory):
    try:
        r = read(directory / "result.json", 50000)
        encode(r)  # refuse NaN and infinities before writing the immutable journal
        return r if isinstance(r, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def check_evidence(j):
    for k, s in j.states.items():
        for h in s["history"]:
            dest = j.home / "jobs" / k / h["stage"] / str(h["round"])
            require(
                digest(result(dest)) == digest(h["result"]), f"Evidence mismatch: {k}"
            )


def run_wave(root, j):
    """The wall budget includes launch overhead. Each watchdog owns one group."""
    require(
        pins(root, j.plan) == j.start["sources"],
        "Reviewed script or declared input changed",
    )
    check_evidence(j)
    begin = time.monotonic()
    now = time.time()
    limits = {k: j.limit(k, now) for k in j.selected}
    if now >= j.expires() or min(limits.values()) <= 0:
        j.record("halt", "Time expired before launch")
        return
    j.record("launch", limits, now)
    running = {}
    outcomes = {}
    try:
        for k, limit in limits.items():
            state = j.states[k]
            work = j.home / "jobs" / k / state["stage"]
            dest = work / str(j.round)
            dest.mkdir(parents=True)
            env = dict(
                {
                    key: value
                    for key, value in os.environ.items()
                    if key
                    in {
                        "PATH",
                        "HOME",
                        "USER",
                        "LANG",
                        "LC_ALL",
                        "TMPDIR",
                        "VIRTUAL_ENV",
                        "LD_LIBRARY_PATH",
                        "CUDA_VISIBLE_DEVICES",
                        "OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS",
                        "HF_HOME",
                        "HF_HUB_CACHE",
                    }
                },
                CONTROL_RESULT=str(dest / "result.json"),
                CONTROL_DIR=str(work),
                CONTROL_TOPIC=k,
                CONTROL_STAGE=state["stage"],
                CONTROL_SECONDS=str(limit),
                CONTROL_ROUND=str(j.round),
            )
            with (dest / "worker.log").open("xb") as log:
                # stdin is a pipe owned only by this controller, not an experiment.
                argv = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("watchdog.py")),
                    str(begin + limit),
                    str(j.home / "STOP"),
                    *j.spec(k)["argv"],
                ]
                running[k] = (
                    subprocess.Popen(
                        argv,
                        stdin=subprocess.PIPE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=env,
                        cwd=root,
                    ),
                    dest,
                )
        while running:
            for k, (proc, dest) in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                proc.stdin.close()
                elapsed = min(time.monotonic() - begin, limits[k])
                outcomes[k] = dict(elapsed=elapsed, code=code, result=result(dest))
                del running[k]
            if running:
                time.sleep(0.02)
    finally:
        for proc, _ in running.values():
            proc.stdin.close()
        for proc, _ in running.values():
            proc.wait()
    j.record("results", outcomes)


def advance(root, home):
    with lock(home):
        j = Journal(home)
        require(j.phase != "start", "Missing initial event")
        if j.phase == "results":
            # Never repeat a paid launch after controller failure.
            j.record(
                "halt", "Interrupted wave, inspect job files before a new campaign"
            )
        while j.phase != "done":
            if (home / "STOP").exists():
                j.record("halt", "Operator stop")
            elif time.time() >= j.expires():
                j.record("halt", "Campaign or review deadline expired")
            elif j.phase in ROLES:
                path = j.issue().with_suffix(".vote")
                if not path.exists():
                    break
                j.record(j.phase, read(path))
            elif j.phase == "launch":
                run_wave(root, j)
        return j


def audit(root, home):
    j = Journal(home)
    require(j.phase != "start", "Empty audit trail")
    require(pins(root, j.plan) == j.start["sources"], "Reviewed inputs changed")
    check_evidence(j)
    return j
