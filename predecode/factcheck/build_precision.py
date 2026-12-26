"""Embed a verified archive of the unmodified primary diagnostic."""
import base64
import hashlib
from pathlib import Path
import zlib

raw = Path("cpu_probe.py").read_bytes()
template = Path("precision_template.py").read_text()
assert hashlib.sha256(raw).hexdigest() in template
needle = 'PRIMARY = ""'
assert template.count(needle) == 1
s = template.replace(needle, 'PRIMARY = "' + base64.b64encode(zlib.compress(raw, 9)).decode() + '"')
compile(s, "cpu_probe_plus.py", "exec")
Path("cpu_probe_plus.py").write_text(s)
print(len(s), hashlib.sha256(s.encode()).hexdigest())
