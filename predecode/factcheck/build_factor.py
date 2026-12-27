"""Build the stand-alone ablation experiment from versioned local source."""

import base64, hashlib, json, zlib
from pathlib import Path
from batch_common import PINNED

files = {}
for name in (
    "batch_common.py",
    "batch_engine.py",
    "multi_files.json",
    "quant_common.py",
    "quant_engine.py",
    "restore_u8.py",
    "split_channels.py",
    "factor_engine.py",
):
    raw = Path(name).read_bytes()
    if name.endswith(".py"):
        compile(raw, name, "exec")
    files[name] = [hashlib.sha256(raw).hexdigest(), base64.b64encode(zlib.compress(raw, 9)).decode()]
text = Path("batch_driver_template.py").read_text().split("def main():")[0]
text = text.replace(
    "Uses the calibration predictions only to choose two projections.",
    "Tests fixed channels, preserving or suppressing their contribution.",
)
text = text.replace("batch_engine.py", "factor_engine.py").replace("batch_output", "factor_output")
text = text.replace("BUNDLE = {}", "BUNDLE = " + json.dumps(files, indent=2, sort_keys=True))
text = text.replace("PINS = {}", "PINS = " + json.dumps(PINNED, indent=2, sort_keys=True))
text += Path("factor_driver_end.py").read_text()
compile(text, "cpu_factor.py", "exec")
Path("cpu_factor.py").write_text(text)
print("cpu_factor.py", len(text), hashlib.sha256(text.encode()).hexdigest())
