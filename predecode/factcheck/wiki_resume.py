"""Resume only the optional all-activation pass, using the frozen worker unchanged."""
from pathlib import Path
import wiki_cpu

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    folder=Path("cache/wiki")
    assert all((folder/(s+".json.gz")).is_file() for s in ("u8","pair","minilm"))
    if (folder/"all.json.gz").exists():
        raise FileExistsError("Complete optional pass is already present.")
    # Only the list of unfinished runs is changed. The capture checks common
    # input hashes, host metadata and group order against the original pass.
    wiki_cpu.MODES=("all",)
    wiki_cpu.run()
