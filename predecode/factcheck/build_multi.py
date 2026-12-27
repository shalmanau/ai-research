"""Assemble the open ONNX panel as a single network-enabled CPU script."""

import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

source = Path("cpu_probe.py").read_text()
tree = ast.parse(source)
wanted = ["digest", "checksum", "versions", "cpu_meta", "stress_test"]
fns = {
    obj.name: ast.get_source_segment(source, obj)
    for obj in tree.body
    if isinstance(obj, ast.FunctionDef) and obj.name in wanted
}
worker = Path("multi_worker_template.py").read_text()
fixtures = json.loads(Path("projection_fixtures.json").read_text())
worker = worker.replace("PROJECTION = {}", "PROJECTION = " + json.dumps(fixtures, sort_keys=True, indent=2))
worker = worker.replace("# BASE_FUNCTIONS", "\n\n\n".join(fns[k] for k in wanted))
compile(worker, "multi_worker.py", "exec")
print("worker", len(worker), hashlib.sha256(worker.encode()).hexdigest())
local = Path("cache/multi/final")
if local.exists():
    (local / "multi_worker.py").write_text(worker)
    (local / "multi_files.json").write_bytes(Path("multi_files.json").read_bytes())
main = Path("multi_driver_template.py")
if main.exists():
    packed = {}
    for name, payload in [
        ("multi_worker.py", worker.encode()),
        ("multi_files.json", Path("multi_files.json").read_bytes()),
    ]:
        packed[name] = [
            hashlib.sha256(payload).hexdigest(),
            base64.b64encode(zlib.compress(payload, 9)).decode(),
        ]
    s = main.read_text().replace("BUNDLE = {}", "BUNDLE = " + json.dumps(packed, sort_keys=True, indent=2))
    compile(s, "cpu_multi.py", "exec")
    Path("cpu_multi.py").write_text(s)
    print("driver", len(s), hashlib.sha256(s.encode()).hexdigest())
