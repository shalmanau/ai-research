"""Reproduce the single-file converter from the graph functions frozen before K."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from batch_common import MODEL

HEADER = '''"""Convert cross-encoder/qnli-electra-base U8 to the exact two-channel K graph.

Python 3.11+, numpy, onnx==1.20.1. No inference or retraining. Local conversion
by default. Use --download to fetch only the pinned public U8 model into memory.
No existing output is replaced. Validate thresholds on your own labelled data.
The model is specific to QNLI. It is not a general factuality checker.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import onnx
from onnx import helper, numpy_helper

'''
CLI = """

def load_source(path):
    if path:
        if not path.is_file() or path.stat().st_size != SIZE:
            raise ValueError(f"expected a {SIZE}-byte local U8 file")
        return path.read_bytes()
    with urlopen(URL, timeout=180) as response:
        return response.read(SIZE + 1)


def publish(path, data):
    if len(data) != OUTPUT_BYTES or digest(data) != OUTPUT_SHA256:
        raise ValueError("unexpected converted graph, check onnx and numpy versions")
    # A same-filesystem hard link publishes a complete file exclusively, even
    # if another process creates the destination while conversion is running.
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".electra-") as directory:
        temporary = Path(directory) / "checked.onnx"
        with temporary.open("xb") as f:
            if f.write(data) != OUTPUT_BYTES:
                raise OSError("incomplete write")
            f.flush()
            os.fsync(f.fileno())
        with temporary.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != OUTPUT_SHA256:
                raise OSError("output verification failed")
        os.link(temporary, path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("source", type=Path, nargs="?", help="local model_quint8_avx2.onnx")
    parser.add_argument("output", type=Path, help="new .onnx file in an existing folder")
    parser.add_argument("--download", action="store_true", help="use the pinned public export instead")
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O so graph checks are active")
    if (args.source is None) != args.download:
        parser.error("specify either a local source file or --download")
    if args.output.is_symlink() or args.output.exists() or not args.output.parent.is_dir():
        parser.error("choose a new output file in an existing directory")
    if args.output.suffix.lower() != ".onnx":
        parser.error("choose an output ending in .onnx")
    try:
        # Conversion verifies the exact SHA-256 and length before ONNX parsing.
        factory = Conversion(load_source(args.source))
        data = variant(factory, CHOSEN)
        publish(args.output, data)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            dict(
                source_sha256=EXPECTED,
                output_sha256=OUTPUT_SHA256,
                bytes=len(data),
                channels=CHOSEN,
                output=str(args.output),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
"""


def assemble():
    restore = Path("restore_u8.py").read_text()
    split = Path("split_channels.py").read_text()
    for path in ("channel_code.sha256", "channel_plan.sha256"):
        for line in Path(path).read_text().splitlines():
            sha, filename = line.split()
            assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == sha
    url, source, size = MODEL["files"]["u8"]
    choice = json.loads(Path("channel_results/selection.json").read_text())
    assert choice["source"] == source and source in restore and str(size) in restore
    channels = choice["choices"]["one"]
    assert channels == {"53": [573], "59": [1427]}
    with Path("channel_results/metrics.csv").open() as stream:
        (row,) = [r for r in csv.DictReader(stream) if r["mode"] == "one"]
    target = row["model_sha256"]
    assert target == "2644bdfa256755179a28f266994808531cfd7120246738f788440259b4dab253"
    text = HEADER
    text += f'URL = "{url}"\n'
    text += f"CHOSEN = {json.dumps(channels)}\n"
    text += f'OUTPUT_SHA256 = "{target}"\n'
    text += f'OUTPUT_BYTES = {int(row["size_bytes"])}\n'
    text += restore[restore.index("EXPECTED = ") : restore.index("def prune(")]
    text += restore[restore.index("class Conversion:") : restore.index("    def variant(")].rstrip()
    text += "\n\n\n"
    text += split[split.index("GROUPS = ") : split.index("def selection(")]
    text += split[split.index("def variant(") : split.index("def main(")].rstrip()
    text += CLI
    compile(text, "convert_electra.py", "exec")
    return text


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    program = assemble()
    path = Path("convert_electra.py")
    if args.write:
        path.write_text(program)
    assert path.read_text() == program
    print("Verified K graph source and converter.", hashlib.sha256(program.encode()).hexdigest())
