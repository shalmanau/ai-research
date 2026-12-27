"""Public file metadata for the exact ONNX revisions in the CPU panel."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


def read(url):
    with urlopen(url, timeout=60) as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cached-index", action="store_true", help="reuse previously downloaded repository metadata"
    )
    args = parser.parse_args()
    models = json.loads(Path("multi_files.json").read_text())["models"]
    objects = {}
    for key, model in models.items():
        name = model["repo"]
        root = model["files"]["tokenizer"][0].rsplit("/", 1)[0]
        revision = root.rsplit("/", 1)[-1]
        api_url = f"https://huggingface.co/api/models/{name}/revision/{revision}?blobs=true"
        if args.cached_index:
            payload = (Path("cache/multi") / (name.replace("/", "_") + ".json")).read_bytes()
        else:
            payload = read(api_url)
        doc = json.loads(payload)
        assert not doc["private"] and doc["id"] == name.replace("-L-", "-L") and doc["sha"] == revision
        config = read(root + "/config.json")
        setup = json.loads(config)
        assert setup.get("pad_token_id", model["pad"]) == model["pad"]
        labels = setup.get("id2label", {})
        targets = {model["files"][t][0][len(root) + 1 :] for t in ("s8", "u8", "fp32")}
        if name.startswith("cross-encoder/"):
            targets.update({"onnx/model_qint8_arm64.onnx", "onnx/model_qint8_avx512_vnni.onnx"})
        exports = {
            x["rfilename"]: dict(bytes=x["size"], sha256=x["lfs"]["sha256"])
            for x in doc["siblings"]
            if x["rfilename"] in targets
        }
        for t in ("s8", "u8", "fp32"):
            path, sha, n = model["files"][t]
            assert exports[path[len(root) + 1 :]] == dict(bytes=n, sha256=sha)
        if name.startswith("cross-encoder/"):
            assert exports["onnx/model_qint8_avx512.onnx"] == exports["onnx/model_qint8_avx512_vnni.onnx"]
        item = dict(
            repo=doc["id"],
            requested=name,
            commit=revision,
            public_url=api_url,
            exports=exports,
            config_url=root + "/config.json",
            config_sha256=hashlib.sha256(config).hexdigest(),
            label_names=labels,
            pad=model["pad"],
            architecture=setup.get("architectures"),
        )
        objects[key] = item
        print(key, labels, "files", len(exports), "hashes", len({x["sha256"] for x in exports.values()}))
    Path("multi_exports.json").write_text(json.dumps(objects, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
