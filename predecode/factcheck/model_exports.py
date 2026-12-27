"""Read public object metadata for the exact revision in the deployment diagnostic."""

import json
from pathlib import Path
from urllib.request import urlopen
from cpu_probe import FILES, ROOT

model = "cross-encoder/nli-MiniLM2-L6-H768"
revision = ROOT.rsplit("/", 1)[-1]
url = f"https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"
with urlopen(url, timeout=30) as f:
    record = json.load(f)
assert record["sha"] == revision
exports = {
    x["rfilename"]: dict(size=x["size"], sha256=x["lfs"]["sha256"])
    for x in record["siblings"]
    if x["rfilename"].startswith("onnx/model_q") or x["rfilename"] == "onnx/model.onnx"
}
for key in ["s8", "u8", "fp32"]:
    path, sha, size = FILES[key]
    assert exports[path[len(ROOT) + 1 :]] == dict(size=size, sha256=sha)
assert exports["onnx/model_qint8_arm64.onnx"] == exports["onnx/model_qint8_avx512.onnx"]
assert exports["onnx/model_qint8_avx512.onnx"] == exports["onnx/model_qint8_avx512_vnni.onnx"]
obj = dict(public_url=url, commit=revision, exports=exports)
Path("model_exports.json").write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
