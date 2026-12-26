"""Build the stand-alone Kaggle source without any cached examples or weights."""

import json
from pathlib import Path

FILES = ["fixtures.json", "get_data.py", "corpus.py", "features.py", "nli.py", "tiny.py", "blind_worker.py"]


def build():
    body = Path("kaggle_template.py").read_text()
    assert body.count("BUNDLE = {}") == 1
    payload = json.dumps({f: Path(f).read_text() for f in FILES}, indent=2, ensure_ascii=True)
    out = Path("kaggle_factcheck_cpu.py")
    out.write_text(body.replace("BUNDLE = {}", "BUNDLE = " + payload))
    compile(out.read_text(), str(out), "exec")
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
