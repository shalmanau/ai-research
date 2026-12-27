"""Separate POSIX watchdog. Its stdin is the controller's liveness pipe."""

import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def supervise(end, stop, argv):
    if time.monotonic() >= end or stop.exists():
        return 126
    child = subprocess.Popen(
        [sys.executable, "-B", *argv], stdin=subprocess.DEVNULL, start_new_session=True
    )
    try:
        # Never leave background group members after the leader returns.
        while True:
            if stop.exists():
                return 126
            left = end - time.monotonic()
            if left <= 0:
                return 124
            if child.poll() is not None:
                return 0 if child.returncode == 0 else 125
            if select.select([sys.stdin], [], [], min(0.05, left))[0]:
                return 126
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


if __name__ == "__main__":
    # Controller cancellation is relayed by EOF, also on crashes or SIGKILL.
    sys.exit(supervise(float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
