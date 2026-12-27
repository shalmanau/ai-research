"""Pack the verified ONNX projection experiment into a single Python script."""

import base64
import hashlib
import json
from pathlib import Path
import zlib
from batch_common import PINNED

files = {}
for name in ("batch_engine.py", "batch_common.py", "multi_files.json"):
    payload = Path(name).read_bytes()
    if name.endswith(".py"):
        compile(payload, name, "exec")
    files[name] = [hashlib.sha256(payload).hexdigest(), base64.b64encode(zlib.compress(payload, 9)).decode()]
s = Path("batch_driver_template.py").read_text()
assert s.count("BUNDLE = {}") == s.count("PINS = {}") == 1
s = s.replace("BUNDLE = {}", "BUNDLE = " + json.dumps(files, sort_keys=True, indent=2))
s = s.replace("PINS = {}", "PINS = " + json.dumps(PINNED, sort_keys=True, indent=2))
compile(s, "cpu_batch.py", "exec")
Path("cpu_batch.py").write_text(s)
print("cpu_batch.py", len(s), hashlib.sha256(s.encode()).hexdigest())
