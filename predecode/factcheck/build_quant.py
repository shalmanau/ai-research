"""Pack the activation experiment using the same execution driver as the projection study."""

import base64
import hashlib
import json
from pathlib import Path
import zlib
from batch_common import PINNED

files = {}
for name in (
    "batch_engine.py",
    "batch_common.py",
    "multi_files.json",
    "quant_engine.py",
    "quant_common.py",
    "restore_u8.py",
):
    b = Path(name).read_bytes()
    if name.endswith(".py"):
        compile(b, name, "exec")
    files[name] = [hashlib.sha256(b).hexdigest(), base64.b64encode(zlib.compress(b, 9)).decode()]
text = Path("batch_driver_template.py").read_text()
assert text.count("BUNDLE = {}") == text.count("PINS = {}") == 1
for source, target in (
    (
        "Uses the calibration predictions only to choose two projections.",
        "Uses calibration outputs to choose two groups without original weights.",
    ),
    ("batch_engine.py", "quant_engine.py"),
    ("projections", "groups"),
    ("batch_output", "quant_output"),
    ("cpu_batch.json.gz", "cpu_quant.json.gz"),
    ('prefix="qnli_"', 'prefix="activation_"'),
):
    assert source in text
    text = text.replace(source, target)
text = text.replace("BUNDLE = {}", "BUNDLE = " + json.dumps(files, sort_keys=True, indent=2))
text = text.replace("PINS = {}", "PINS = " + json.dumps(PINNED, sort_keys=True, indent=2))
compile(text, "cpu_quant.py", "exec")
Path("cpu_quant.py").write_text(text)
print("cpu_quant.py", len(text), hashlib.sha256(text.encode()).hexdigest())
