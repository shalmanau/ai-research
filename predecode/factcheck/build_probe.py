"""Assemble the same self-checking CPU probe for local and private Kaggle execution."""

import json
from pathlib import Path
import hashlib

s = Path("probe_template.py").read_text()
assert s.count("PROJECTION = {}") == 1
s = s.replace(
    "PROJECTION = {}",
    "PROJECTION = "
    + json.dumps(json.loads(Path("projection_fixtures.json").read_text()), indent=2, sort_keys=True),
)
compile(s, "cpu_probe.py", "exec")
Path("cpu_probe.py").write_text(s)
print(len(s), hashlib.sha256(s.encode()).hexdigest())
