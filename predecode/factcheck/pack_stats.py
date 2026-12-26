"""Export single-word document frequencies by numeric IDs. No sentences."""

import gzip
import json
from pathlib import Path
import struct
from corpus import CACHE, hid


def pack():
    n, f = json.loads((CACHE / "idf.json").read_text())
    values = {hid(k): v for k, v in f.items()}
    if len(values) != len(f):
        raise ValueError("ID collision")
    Path("models").mkdir(exist_ok=True)
    with gzip.GzipFile("models/term_df.bin.gz", "wb", mtime=0) as g:
        g.write(struct.pack("<I", n))
        for key in sorted(values):
            g.write(struct.pack("<QH", key, values[key]))


if __name__ == "__main__":
    pack()
