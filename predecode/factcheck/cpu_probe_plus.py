"""Two isolated CPU passes, unchanged primary and the registered precision control.

On Kaggle, run this single Python Script privately with Internet enabled. The
first child writes cpu_probe.json.gz and the second cpu_probe_precision.json.gz.
The two scripts have identical input logic, both check public files by SHA-256,
and the only changed runtime option is session.x64quantprecision. No labels are
retrieved by model workers. Outside Kaggle, --reuse-primary is accepted when
the unmodified primary script has just run in the current environment.
"""

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zlib

PRIMARY = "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"
PRIMARY_SHA = "2196a7880efe9c6067eea460db94c3b4ff928b7d05921a3b8204d97c1293123d"
KAGGLE = Path("/kaggle/working").is_dir()
ROOT = Path("/kaggle/working") if KAGGLE else Path(__file__).resolve().parent
OUT = ROOT if KAGGLE else ROOT / "cache" / "portability"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sources():
    primary = zlib.decompress(base64.b64decode(PRIMARY))
    assert sha(primary) == PRIMARY_SHA
    needle = b"    cfg.graph_optimization_level = getattr(ort.GraphOptimizationLevel, level)"
    setting = b'    cfg.add_session_config_entry("session.x64quantprecision", "1")'
    which = b'        requested = ["s8", "u8", "fp32"]'
    assert primary.count(needle) == primary.count(which) == 1
    control = primary.replace(needle, needle + b"\n" + setting)
    control = control.replace(which, b'        requested = ["s8"]')
    return primary, control


def validate(path, source, expected):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    assert d["metadata"]["script_sha256"] == sha(source)
    assert set(d["results"]) == set(expected)
    assert all(len(m["ORT_ENABLE_ALL"]["batched"]) == 277 for m in d["results"].values())
    return d


def run():
    primary, control = sources()
    base = Path("/kaggle/temp") if KAGGLE else ROOT / "cache" / "tmp"
    base.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="precision_") as folder:
        folder = Path(folder)
        inner = OUT if KAGGLE else folder / "cache" / "portability"
        if not KAGGLE:
            for name in ("tokenizer.json", "onnx/model_qint8_avx512_vnni.onnx"):
                exact = ROOT / "cache" / "nli" / name
                if exact.exists():
                    target = folder / "cache" / "nli" / name
                    target.parent.mkdir(exist_ok=True, parents=True)
                    os.link(exact, target)
        first = folder / "cpu_probe.py"
        second = folder / "cpu_probe_s8.py"
        first.write_bytes(primary)
        second.write_bytes(control)
        print("Primary, control SHA", sha(primary), sha(control), flush=True)
        if KAGGLE or "--reuse-primary" not in sys.argv:
            subprocess.run([sys.executable, "-B", "-u", str(first)], check=True)
            if not KAGGLE:
                shutil.copyfile(inner / "cpu_probe.json.gz", OUT / "cpu_probe.json.gz")
        a = validate(OUT / "cpu_probe.json.gz", primary, ("s8", "u8", "fp32"))
        print("Starting S8 with session.x64quantprecision=1", flush=True)
        subprocess.run([sys.executable, "-B", "-u", str(second)], check=True)
        result = inner / "cpu_probe_s8.json.gz"
        b = validate(result, control, ("s8",))
        for key in ["inputs", "versions", "host", "ort_build", "execution"]:
            assert a["metadata"][key] == b["metadata"][key], key
        for opt in ("ORT_ENABLE_ALL", "ORT_DISABLE_ALL"):
            x, y = [obj["results"]["s8"][opt] for obj in (a, b)]
            for key, rows in x.items():
                if key != "profile":
                    assert [r[:2] for r in rows] == [r[:2] for r in y[key]]
        dest = OUT / "cpu_probe_precision.json.gz"
        result.replace(dest)
        print("Control output", dest.name, sha(dest.read_bytes()), flush=True)


if __name__ == "__main__":
    run()
