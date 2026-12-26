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

PRIMARY = ""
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
