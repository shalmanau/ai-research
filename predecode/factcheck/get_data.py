"""Public, version-pinned fixtures. No code from a model repository is run."""

import hashlib
import json
from pathlib import Path
import shutil
import urllib.request

RAG = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset"
FRANK = "https://raw.githubusercontent.com/artidoro/frank/80a88fb12cc0bfc17ff6ee2c5ebb0c4f4dd8a5f4/data"
NLI = "https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
TINY = "https://huggingface.co/KRLabsOrg/tinylettuce-ettin-17m-en/resolve/358bde44e672cc11d838f1de1c1bda140109385b"
FILES = {
    "rag/response.jsonl": f"{RAG}/response.jsonl",
    "rag/source_info.jsonl": f"{RAG}/source_info.jsonl",
    "frank/human_annotations_sentence.json": f"{FRANK}/human_annotations_sentence.json",
    **{
        f"nli/{f}": f"{NLI}/{f}"
        for f in ["tokenizer.json", "config.json", "onnx/model_qint8_avx512_vnni.onnx"]
    },
    **{
        f"tiny/{f}": f"{TINY}/{f}"
        for f in [
            "config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors",
        ]
    },
}


def fetch():
    manifest = Path("fixtures.json")
    pinned = json.loads(manifest.read_text()) if manifest.exists() else {}
    output = {}
    for rel, url in FILES.items():
        dest = Path("cache") / rel
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            print("fetch", rel)
            scratch = dest.with_suffix(".part")
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=60) as res, scratch.open("wb") as fd:
                        shutil.copyfileobj(res, fd)
                    break
                except OSError:
                    if attempt == 2:
                        raise
            scratch.replace(dest)
        with dest.open("rb") as fd:
            checksum = hashlib.file_digest(fd, "sha256").hexdigest()
        meta = {"sha256": checksum, "bytes": dest.stat().st_size, "source": url}
        if pinned and meta != pinned.get(rel):
            raise ValueError(f"{rel}: mismatch with frozen source manifest")
        output[rel] = meta
        print(rel, meta["bytes"])
    if not pinned:
        manifest.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    fetch()
