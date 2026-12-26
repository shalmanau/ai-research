"""Assemble the arithmetic-only checker, excluding all model/API/download code."""

import ast
import json
from pathlib import Path

source = Path("cpu_probe.py").read_text()
tree = ast.parse(source)
wanted = ["digest", "checksum", "cpu_meta", "open_session", "profile", "stress_test"]
fns = {
    obj.name: ast.get_source_segment(source, obj)
    for obj in tree.body
    if isinstance(obj, ast.FunctionDef) and obj.name in wanted
}
fixture = ast.literal_eval(
    next(obj for obj in tree.body if isinstance(obj, ast.Assign) and obj.targets[0].id == "PROJECTION").value
)
assert fixture == json.loads(Path("projection_fixtures.json").read_text())
block = """import base64
from collections import Counter
import hashlib
import platform
import zlib

PROJECTION = """
block += json.dumps(fixture, indent=2, sort_keys=True)
block += "\n\n\n" + "\n\n\n".join(fns[k] for k in wanted)
s = Path("check_cpu.py").read_text()
s = s.replace("from cpu_probe import cpu_meta, stress_test", block)
s = s.replace('patch("cpu_probe.open_session",', 'patch(__name__ + ".open_session",')
s = s.replace('    root = Path(__file__).resolve().parent\n', '')
start = s.index('    tmp = root / "cache" / "tmp"')
end = s.index('prefix="arithmetic_"', start)
s = s[:start] + "    with tempfile.TemporaryDirectory(" + s[end:]
assert all(k not in s for k in ("cpu_probe", "urllib", "subprocess", "http:", "https:"))
compile(s, "quick_cpu.py", "exec")
Path("quick_cpu.py").write_text(s)
print("Standalone arithmetic-only preflight", len(s.encode()), "bytes")
