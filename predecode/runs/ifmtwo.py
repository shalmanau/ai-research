"""CPU-only replication on the IFM Part I 336B-token releases. No training.

Kaggle: Python script with Internet ON, accelerator None. The default runs both
models, keeps weights only in a temporary directory, and exports ifm_results/.
Local: python ifm_job.py --self-test  (fully offline)
       python ifm_job.py --check-inputs  (tokenizer + three small public tables)
       python ifm_job.py --run  (full job, several GB, requires network)

Reference sources (fixed revision). No code from those sites runs here.
https://arxiv.org/abs/2610.23036
https://github.com/ifm-ai/xllm-loop/tree/755c7b3a91081fe0f83500eabd53bd2490b8b745/xllm
  models/looped.py:50,269,364,390,482,534,584
  models/transformer.py:119,169,525,569 and modules/rms_norm.py:99-112
  modules/{rotary_positional_embedding,causal_attention,multihead_attention,
           normalized_feedforward_network}.py
  paper_part1/native_inference.py and data/dataset_streamer/tokenizer/huggingface.py

PyTorch FP32 inference on the authors' BF16 parameters, with standard causal
SDPA in place of CUDA FlashAttention-3. This is an independent implementation.
The first position never sees a suffix. h0 is after the model-specific prelude.
"""
import os
for _var in ("OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "3"

import csv
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import struct
import sys
import tempfile
import time
import traceback
import numpy as np
import torch as t
import torch.nn.functional as F

t.set_num_threads(3)
try:
    t.set_num_interop_threads(1)
except RuntimeError:
    pass
t.set_float32_matmul_precision("highest")
T0 = time.monotonic()
XLLM = "755c7b3a91081fe0f83500eabd53bd2490b8b745"
HF = "https://huggingface.co/"
SHARD = "model-00001-of-00001.safetensors"
SPECS = {
    # rev, sha256(shard), sha256(config.json), sha256(artifact_manifest.json), p, d, L, c
    "middle": ("38a1464ce82cbb68e3d088fc2b87e5b2c5427482",
               "5ddec89553a69d883ff305e1af1cbe90caf1fd6c5bc4bd78383fabd1e4a20b49",
               "c4ce5956fd0941a0cc6574e3ccb39ee220b4acd0936f418e82ce4c3978eb2bcd",
               "c0ff44a391e5c50304850f8f1c4696facb1eb10ef1e1e0130bdd080b9270df3b", 8, 12, 8, 8),
    "ouro": ("e87db19b5e9d5bc188ca2230e0299f260ba579ee",
             "8a91a2536b42f09d369cb087971d7ab141339b1739e6691845adeaa1d99711ab",
             "2bf3b8411ce42c5005f55080579673319ae72423712418f0883da680302df9d2",
             "77c9bc823f89a086e711d96c64d92cfdc4d10cf8c2bc411d3bebc763c7e222c9", 0, 28, 4, 0)
}
TOKEN_SHA = "e0046eb3a1adc60249aa5310d1adfdb7ae5159f4a22126ac44b260fb424ac944"
HEADER_SHA = "93093cb1c711f2893176bc4fc4f4c75c93aeb72aaa9bf0ec6f26705a037bb3de"
INDEX_SHA = "a09d4252c73cc39fc3fc4b601605058d96fb6f5aed6a2272aecb1a8c376144bd"
NBYTES = 2993361968
WT = "datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/"
AG = "datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/"
# URLs, byte lengths, SHA256(parquet), SHA256(first 6x128 native int64 IDs, little endian).
DATA = {
    "validation": (HF+WT+"validation-00000-of-00001.parquet", 657209,
                   "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
                   "8f4c51521faa5f21c7e3ff0045a3b63dbace98b89da0aaad7a30c8369a3ce429"),
    "test": (HF+WT+"test-00000-of-00001.parquet", 732610,
             "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
             "c9556401171d81f6041005c20fb9742e4d077bbb36f60723c3ac312a24b9c556"),
    "news": (HF+AG+"test-00000-of-00001.parquet", 1234829,
             "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
             "7473b814b121ea045e7d491892d8f38349d99c12d7f2a076b24f1910157a6ef3")
}
BOS, EOS, BASE_VOCAB = 0, 1, 250000
SEED = 896211
SCORE_NAMES = ["agree_full", "next_correct", "next_nll_nats", "kl_full_to_candidate"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def say(*items):
    print(f"[{time.monotonic()-T0:8.1f}s]", *items, flush=True)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                              default=lambda x: x.item())+"\n", encoding="utf-8")
    tmp.replace(path)


def rows_csv(path, rows):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".writing")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            digest.update(b)
    return digest.hexdigest()


def ids_sha(q):
    return hashlib.sha256(np.asarray(q, dtype="<i8").tobytes()).hexdigest()


def root(tag):
    return HF+f"IFM/LoopedLM-P1-dense-{tag}-336b/resolve/{SPECS[tag][0]}/"


def fetch(url, path, checksum, size):
    """Anon public GET. Resume dropped transfers. Never accept a short object."""
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size and sha(path) == checksum:
        return path
    tmp = path.with_name(path.name+".part")
    for trial in range(7):
        pos = tmp.stat().st_size if tmp.exists() else 0
        if pos >= size:
            if pos == size and sha(tmp) == checksum:
                tmp.replace(path)
                return path
            tmp.unlink()
            pos = 0
        headers = {"Accept-Encoding": "identity"}
        if pos:
            headers["Range"] = f"bytes={pos}-"
        try:
            say("GET", path.name, f"{pos}/{size}", "attempt", trial+1)
            suffix = ("", "?download=true", "?download=1")[trial % 3]
            with requests.get(url+suffix, headers=headers, stream=True, timeout=(25, 150)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    require(response.headers.get("Content-Range", "").startswith(f"bytes {pos}-"),
                            "unexpected HTTP byte range")
                else:
                    require(response.status_code == 200, "unexpected HTTP status")
                    pos = 0
                next_message = pos+(512 << 20)
                with tmp.open("ab" if pos else "wb") as out:
                    for part in response.iter_content(4 << 20):
                        out.write(part)
                        if out.tell() >= next_message:
                            say("downloaded", out.tell(), "bytes")
                            next_message += 512 << 20
            require(tmp.stat().st_size == size, "wrong object size")
            require(sha(tmp) == checksum, "SHA256 mismatch")
            tmp.replace(path)
            return path
        except (requests.RequestException, OSError, ValueError) as err:
            # Do not log temporary signed URLs from the redirect chain.
            say(path.name, type(err).__name__, getattr(getattr(err, "response", None), "status_code", ""))
            if trial == 6:
                raise RuntimeError(f"unable to verify public object {url}") from None
            time.sleep(min(2**trial, 20))


def prepare(tmp):
    """Exactly native/texts.py. Tokenize records separately with a trailing LF."""
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    fp = fetch(root("middle")+"tokenizer/tokenizer.json", tmp/"tokenizer.json", TOKEN_SHA, 20636512)
    tok = Tokenizer.from_file(str(fp))
    require((tok.get_vocab_size(), tok.get_vocab_size(False)) == (250624, BASE_VOCAB), "wrong vocabulary")
    require(tok.token_to_id("<|begin_of_text|>") == BOS, "BOS")
    require(tok.token_to_id("<|endoftext|>") == EOS, "EOS")
    result, info = {}, {}
    for name, (url, size, checksum, fingerprint) in DATA.items():
        fp = fetch(url, tmp/f"{name}.parquet", checksum, size)
        seq, records = [], []
        for batch in pq.ParquetFile(fp).iter_batches(batch_size=512, columns=["text"]):
            for row, s in enumerate(batch[0].to_pylist()):
                if s.strip():
                    seq.extend(tok.encode(s.strip()+"\n", add_special_tokens=False).ids)
                    records.append((row, len(seq)))
                    if len(seq) >= 768:
                        break
            if len(seq) >= 768:
                break
        q = t.tensor(seq[:768], dtype=t.long).reshape(6, 128)
        require(ids_sha(q) == fingerprint, f"{name}: mismatched text or tokenizer")
        require(bool(((q >= 2) & (q < BASE_VOCAB)).all()), f"special token in {name}")
        info[name] = dict(url=url, parquet_sha=checksum, token_sha=fingerprint, rows_and_ends=records)
        result[name] = q
        say("input verified", name, fingerprint)
    # A matched group with exactly the same 123 target IDs per row after the extra BOS.
    result["validation_bos"] = t.cat([t.full((6, 1), BOS), result["validation"]], dim=1)
    return result, info


def metadata(tag, tmp):
    revision, checkpoint, conf, manifest, p, d, L, c = SPECS[tag]
    base = root(tag)
    doc = json.loads(fetch(base+"artifact_manifest.json", tmp/"manifest.json", manifest,
                           2039 if tag == "middle" else 2037).read_bytes())
    require(doc["model"]["name"] == "dense_"+tag, "manifest model")
    require(doc["model"]["tensor_count"] == 255, "manifest tensor count")
    entries = {item["path"]: item for item in doc["files"]}
    for name, digest in [(SHARD, checkpoint), ("config.json", conf), ("tokenizer/tokenizer.json", TOKEN_SHA),
                         ("model.safetensors.index.json", INDEX_SHA)]:
        require(entries[name]["sha256"] == digest, f"manifest mismatch: {name}")
    cfg = json.loads(fetch(base+"config.json", tmp/"config.json", conf,
                           entries["config.json"]["size_bytes"]).read_bytes())["model"]
    expected = dict(arch="huginn" if p else "transformer", model_dim=1536, vocab_size=250624,
                    num_heads=24, num_kv_heads=6, num_layers=28, head_dim=64, rope_head_dim=64,
                    rmsnorm_eps=1e-6, layernorm_num_groups=1, apply_rmsnorm=True, qknorm=False,
                    norm_affine=True, swiglu=True, ffn_hidden_dim=4352, apply_attn_gate=False,
                    rope_base=1e6, scale_emb=False, loop_times=L, loop_input_injection="none",
                    dense_prelude_input_injection="none")
    if p:
        expected.update(huginn_input_injection="none", huginn_state_init="input",
                        huginn_prelude_layers=p, huginn_recurrent_layers=d, huginn_coda_layers=c,
                        huginn_hierarchical_state="none")
    else:
        expected.update(loop_start_layer=0, loop_end_layers=d)
    for k, v in expected.items():
        require(cfg[k] == v, f"unsupported {k}={cfg[k]}")
    return cfg, dict(revision=revision, shard_sha=checkpoint, config_sha=conf, manifest_sha=manifest,
                     index_sha=INDEX_SHA, header_sha=HEADER_SHA, xllm_commit=XLLM, source=base, config=cfg)


def shapes(cfg):
    d, f = cfg["model_dim"], cfg["ffn_hidden_dim"]
    v = cfg["vocab_size"]
    kv = cfg["head_dim"]*cfg["num_kv_heads"]
    layout = {"embed.weight": (v, d), "output.final_norm.weight": (d,), "output.output.weight": (v, d)}
    for j in range(cfg["num_layers"]):
        for name, dims in {
            "attention.norm": (d,), "attention.wq": (d,d), "attention.wk": (kv,d),
            "attention.wv": (kv,d), "attention.wo": (d,d), "nffn.norm": (d,),
            "nffn.fc1": (f,d), "nffn.fc3": (f,d), "nffn.fc2": (d,f)
        }.items():
            layout[f"layers.{j}.{name}.weight"] = dims
    return layout


def load(tag, tmp, dest):
    from safetensors import safe_open
    cfg, meta = metadata(tag, tmp)
    _, digest, _, _, p, d, L, c = SPECS[tag]
    path = fetch(root(tag)+SHARD, tmp/SHARD, digest, NBYTES)
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        require(n == 26664 and hashlib.sha256(f.read(n)).hexdigest() == HEADER_SHA, "safetensors header")
    layout = shapes(cfg)
    count = sum(math.prod(shape) for shape in layout.values())
    require(count == 1496667648, "parameter count")
    with safe_open(str(path), framework="pt", device="cpu") as src:
        require(set(src.keys()) == set(layout), "tensor names")
        def value(name):
            v = src.get_tensor(name)
            require(v.dtype == t.bfloat16 and tuple(v.shape) == layout[name], f"tensor type or shape: {name}")
            return v.float()
        model = Model(tag, cfg, value, (p, d, L, c))
    meta.update(parameters=count, scalar_type="BF16 stored, FP32 CPU execution", rmsnorm="1 + stored weight",
                order=[p, d, L, c], logits="independent full-vocabulary output after coda and norm")
    save(dest/"model.json", meta)
    return model


def rms(x, weight, eps):
    return (x * t.rsqrt(x.square().mean(-1, keepdim=True) + eps)) * weight


class Model:
    def __init__(self, tag, cfg, value, schedule):
        self.tag = "ifm-"+tag
        self.lead, self.core, self.L, self.tail = schedule
        self.p = range(self.lead)
        self.r = range(self.lead, self.lead+self.core)
        self.c = range(self.lead+self.core, self.lead+self.core+self.tail)
        self.H, self.G, self.d = cfg["num_heads"], cfg["num_kv_heads"], cfg["head_dim"]
        self.D, self.V = cfg["model_dim"], cfg["vocab_size"]
        self.base, self.eps = cfg["rope_base"], cfg["rmsnorm_eps"]
        self.embedding = value("embed.weight")
        self.final_weight = 1.0 + value("output.final_norm.weight")
        self.output = value("output.output.weight")
        self.blocks = []
        for j in range(cfg["num_layers"]):
            def get(name):
                return value(f"layers.{j}.{name}.weight")
            # xLLM stores zero-centred RMSNorm affine parameters. No bias tensors exist.
            self.blocks.append((
                1.0 + get("attention.norm"),
                t.cat([get(f"attention.w{i}") for i in "qkv"]),
                get("attention.wo"),
                1.0 + get("nffn.norm"),
                t.cat([get("nffn.fc1"), get("nffn.fc3")]),
                get("nffn.fc2")))
        require(self.H*self.d == self.D and self.H % self.G == 0, "attention shape")
        require(len(self.blocks) == self.lead+self.core+self.tail, "schedule")
        dtype = self.embedding.dtype
        freq = t.tensor([self.base**(i/self.d) for i in range(0, self.d, 2)], dtype=dtype).reciprocal()
        angles = t.outer(t.arange(256, dtype=dtype), freq)
        self.rot = t.polar(t.ones_like(angles), angles)[:, None]

    def rope(self, h):
        pairs = t.view_as_complex(h.unflatten(-1, (-1, 2)))
        return t.view_as_real(pairs * self.rot[:h.size(1)]).flatten(-2)

    def layer(self, x, j, rate=1., hook=None):
        """rate scales each residual branch, with the exact row-wise epsilon correction."""
        nw, qkv, wo, fw, fc13, fc2 = self.blocks[j]
        b, length, _ = x.shape
        hd, kv, copies = self.d, self.G*self.d, self.H//self.G
        eps = self.eps*rate**2
        y = rms(x, nw, eps)
        if length == 1 and hook is None:
            v = F.linear(y, qkv[-kv:]).view(b, 1, self.G, hd)
            attended = v.repeat_interleave(copies, dim=2).flatten(-2)
        else:
            q, k, v = F.linear(y, qkv).split((self.D, kv, kv), dim=-1)
            q = self.rope(q.view(b, length, self.H, hd))
            k = self.rope(k.view(b, length, self.G, hd))
            v = v.view(b, length, self.G, hd)
            if hook is not None:
                k, v = hook(j, k, v)
            k, v = k.repeat_interleave(copies, dim=2), v.repeat_interleave(copies, dim=2)
            z = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), is_causal=True)
            attended = z.transpose(1, 2).reshape(b, length, self.D)
        x = x + rate*F.linear(attended, wo)
        a, b = F.linear(rms(x, fw, eps), fc13).chunk(2, dim=-1)
        return x + rate*F.linear(F.silu(a)*b, fc2)

    def layers(self, x, schedule, **kwargs):
        for j in schedule:
            x = self.layer(x, j, **kwargs)
        return x

    def enter(self, ids):
        return self.layers(self.embedding[ids], self.p)

    def step(self, h, **kwargs):
        return self.layers(h, self.r, **kwargs)

    def read(self, h):
        return rms(self.layers(h, self.c), self.final_weight, self.eps)

    def logits(self, features):
        return F.linear(features, self.output)

    def trace(self, ids, stop):
        x = [self.enter(ids)]
        for _ in range(stop):
            x.append(self.step(x[-1]))
        return x


def literal(m, ids, raw=None):
    """Separate unfused implementation. No complex rotation, fused SDPA or packed matrices."""
    def norm(x, gain):
        return x / t.sqrt(t.sum(x**2, dim=-1, keepdim=True)/m.D + m.eps) * gain
    def rotate(x):
        ix = t.arange(0, m.d, 2, dtype=x.dtype)
        angle = t.arange(x.size(1), dtype=x.dtype)[:, None, None] / (m.base ** (ix/m.d))
        a, b = x[..., ::2], x[..., 1::2]
        return t.stack((a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()), -1).flatten(-2)
    if raw is not None:
        x = F.embedding(ids, raw["embed.weight"])
    else:
        x = m.embedding[ids]
    causal = t.tril(t.ones(ids.shape[1], ids.shape[1], dtype=t.bool))
    schedule = list(m.p) + list(m.r)*m.L + list(m.c)
    for j in schedule:
        if raw is not None:
            def at(key):
                return raw[f"layers.{j}.{key}.weight"]
            nw, fw = 1+at("attention.norm"), 1+at("nffn.norm")
            wq, wk, wv, wo = [at("attention.w"+proj) for proj in ("q", "k", "v", "o")]
            w1, w2, w3 = [at("nffn.fc"+proj) for proj in "123"]
        else:
            nw, packed, wo, fw, packed_ff, w2 = m.blocks[j]
            wq, wk, wv = packed.split((m.D, m.G*m.d, m.G*m.d))
            w1, w3 = packed_ff.chunk(2)
        y = norm(x, nw)
        q = rotate((y @ wq.T).unflatten(-1, (m.H,m.d)))
        k = rotate((y @ wk.T).unflatten(-1, (m.G,m.d)))
        v = (y @ wv.T).unflatten(-1, (m.G,m.d))
        ix = t.arange(m.H) // (m.H//m.G)
        score = t.einsum("bihd,bjhd->bhij", q, k[:, :, ix]) / math.sqrt(m.d)
        prob = score.masked_fill(~causal, -math.inf).softmax(-1)
        av = t.einsum("bhij,bjhd->bihd", prob, v[:, :, ix]).flatten(-2)
        x = x + av @ wo.T
        y = norm(x, fw)
        h = y @ w1.T
        x = x + ((h*h.sigmoid())*(y @ w3.T)) @ w2.T
    return norm(x, 1+raw["output.final_norm.weight"] if raw is not None else m.final_weight)


def maxrel(a, b):
    return float((a-b).norm()/b.norm().clamp_min(1e-20))


def shift(x, pos, factor):
    y = x.clone()
    y[:, pos] *= factor
    return y


def graft(x, pos, donor, how="state"):
    out = x.clone()
    cur = x[:, pos]
    length = lambda v: v.norm(dim=-1, keepdim=True).clamp_min(1e-20)
    if how == "radius":
        donor = cur * (length(donor)/length(cur))
    elif how == "direction":
        donor = donor * (length(cur)/length(donor))
    out[:, pos] = donor
    return out


def dilate(x, a, first):
    factor = x.new_full((*x.shape[:2],1), a)
    factor[:, 0] = first
    return x*factor, factor


def first_stats(data):
    start, end = data["start"], data["end"]
    lengths, cos = data["length"], data["cos"]
    turns = cos.argmin(0)+start+1
    minimum = lengths.argmin(0)+start
    event = np.where(lengths < .08*data["pre"][-1][None,None],
                     np.arange(start, end+1)[:,None,None], end+1).min(0)
    n = turns.shape[1]-1  # final column is BOS, outside the 256 ordinary IDs
    for j, a in enumerate(data["scale"]):
        u, v, w = turns[j,:n], minimum[j,:n], event[j,:n]
        yield dict(alpha=a, start=start, end=end, n=n, median_bend=np.median(u),
                   median_min=np.median(v), median_event=np.median(w),
                   median_cos=np.median(cos[:,j,:n].min(0)),
                   length_start=np.median(lengths[0,j,:n]), length_end=np.median(lengths[-1,j,:n]),
                   length_min=np.median(lengths[:,j,:n].min(0)),
                   event_fraction=(w <= end).mean(), later=(u > turns[1,:n]).mean(),
                   earlier=(u < turns[1,:n]).mean(), agreement=(u == np.median(u)).mean(),
                   bos_bend=turns[j,-1], bos_min=minimum[j,-1], bos_event=event[j,-1])


def first(m, dest, n=256):
    vocab = min(BASE_VOCAB,m.V)
    tokens = np.r_[np.random.default_rng(SEED).choice(np.arange(2, vocab), n, replace=False), BOS]
    ids = t.as_tensor(tokens[:, None])
    start, end = m.L//2, 2*m.L
    pre = t.stack(m.trace(ids, start)).squeeze(2)
    scale = np.array([.5, 1., 2.])
    x = pre[-1][None] * pre.new_tensor(scale)[:,None,None]
    x = x.reshape(-1,1,m.D)
    vector = lambda a: a.reshape(len(scale), len(ids), m.D)
    length = lambda a: vector(a).norm(dim=-1)
    norms, angle, radial, means = [length(x)], [], [], [vector(x).mean(1)]
    for _ in range(start, end):
        y = m.step(x)
        angle.append(F.cosine_similarity(vector(x), vector(y), dim=-1))
        radial.append(((vector(y)-vector(x))*vector(x)).sum(-1)/length(x).clamp_min(1e-10))
        norms.append(length(y))
        means.append(vector(y).mean(1))
        x = y
    arr = lambda rows: t.stack(rows).numpy()
    data = dict(pre=pre.norm(dim=-1).numpy(), length=arr(norms), cos=arr(angle),
                radius=arr(radial), pre_mean=pre.mean(1).numpy(), zmean=arr(means),
                energy_mean=pre.square().sum(-1).mean(1).numpy(), scale=scale,
                token=tokens, start=start, end=end, L=m.L)
    require(all(np.isfinite(val).all() for val in data.values()), "nonfinite first trajectory")
    np.savez_compressed(dest/f"{m.tag}.npz", **data)
    rows = [dict(model=m.tag,lead=m.lead,core=m.core,tail=m.tail,L=m.L,**r) for r in first_stats(data)]
    rows_csv(dest/"first.csv", rows)
    say(m.tag, "first", [(r["alpha"], r["median_bend"], round(r["median_cos"],5)) for r in rows])
    return rows


def kv_tables(m, iso, k, r):
    """Two independent first-position channels per shared layer, including the coda."""
    def take(x, layers):
        recorded = {}
        def keep(j, key, value):
            recorded[j] = key.clone(), value.clone()
            return key, value
        m.layers(x, layers, hook=keep)
        return recorded
    shared = [take(iso[i], m.r) for i in range(k+r)]
    return [(shared[i], shared[i+r]) for i in range(k)] + [(take(iso[k], m.c), take(iso[k+r], m.c))]


def mixed_readout(m, h, tables, mode):
    """Clamp outgoing K,V independently, so feedback into token 0 cannot confound the split."""
    i = 0
    def patch(j, key, value):
        native, ahead = tables[i]
        key, value = key.clone(), value.clone()
        key[:, :1] = (ahead if "K" in mode else native)[j][0]
        value[:, :1] = (ahead if "V" in mode else native)[j][1]
        return key, value
    for i in range(len(tables)-1):
        h = m.step(h, hook=patch)
    i = len(tables)-1
    return rms(m.layers(h, m.c, hook=patch), m.final_weight, m.eps)


class Scores:
    """Full-vocabulary teacher probabilities are for scoring only, never fed to a method."""
    def __init__(self, m, ids, goal, dest, split, offset, verbose, chunk=128):
        self.m, self.dest, self.split = m, dest, split
        self.offset, self.verbose = offset, verbose
        self.truth = ids[:, offset+1:]
        n = self.truth.numel()
        self.blocks = [slice(i, min(i+chunk, n)) for i in range(0, n, chunk)]
        self.lp = goal.new_empty((n, m.V))
        features = self.flat(goal)
        self.top = ids.new_empty(n)
        self.own = ids[:, offset:-1].reshape(-1)
        self.gaps = []
        gold = self.truth.reshape(-1)
        for sl in self.blocks:
            logits = m.logits(features[sl])
            self.top[sl] = logits.argmax(-1)
            self.lp[sl] = F.log_softmax(logits, dim=-1)
            ce = F.cross_entropy(logits, gold[sl], reduction="none")
            self.gaps.append(float((ce+self.lp[sl].gather(1,gold[sl,None]).squeeze(1)).abs().max()))
        self.prob = self.lp.exp()
        self.rows, self.keys = [], set()
        self.base = self.add(goal, "ref", "native", m.L, -1, final=True, teacher=True)

    def flat(self, x):
        return x[:, self.offset:-1].reshape(-1, self.m.D)

    def sanity(self):
        target = self.truth.roll(31 % self.truth.shape[1], dims=1).reshape(-1)
        nll = lambda y: float(-self.lp.gather(1,y[:,None]).double().mean())
        measured, permuted = self.base["nll"], nll(target)
        uniform = math.log(self.m.V)
        require(abs(nll(self.truth.reshape(-1))-measured)<1e-6 and max(self.gaps)<1e-4, "inconsistent CE")
        return dict(nll=measured, shuffled31_nll=permuted, current_token_nll=nll(self.own),
                    uniform_nll=uniform, true_better_than_both=measured < min(permuted, uniform),
                    max_ce_error=max(self.gaps), accuracy=self.base["accuracy"],
                    self_kl=self.base["kl"], self_agree=self.base["agree"])

    def add(self, h, method, name, k, start, final=False, teacher=False):
        key = (method, name, k, start)
        require(key not in self.keys, str(key))
        self.keys.add(key)
        features = self.flat(h if final else self.m.read(h))
        gold = self.truth.reshape(-1)
        out = self.lp.new_empty(len(gold), 4)
        for sl in self.blocks:
            lp, best = self.lp[sl], self.top[sl]
            if teacher:
                logp, pred = lp, best
            else:
                logits = self.m.logits(features[sl])
                logp, pred = logits.log_softmax(-1), logits.argmax(-1)
            y = gold[sl]
            out[sl] = t.stack([pred==best, pred==y, -logp.gather(1,y[:,None]).squeeze(1),
                               (self.prob[sl]*(lp-logp)).sum(-1)], -1)
        a = out.reshape(*self.truth.shape, 4).numpy()
        require(np.isfinite(a).all(), "nonfinite "+str(key))
        agree, acc, nll, kl = a.astype("d").mean((0,1))
        require(kl > -1e-4, "KL < 0: "+str(key))
        file = f"piece-{len(self.rows):04d}.npz"
        np.savez_compressed(self.dest/file, stats=a[None])
        row = dict(model=self.m.tag, split=self.split, method=method, treatment=name,
                   k=k, start=start, piece=file, item=0, sequences=len(a), positions=len(gold),
                   agree=100*agree, accuracy=100*acc, nll=nll, kl=kl, ppl=float(np.exp(min(nll,700))))
        self.rows.append(row)
        rows_csv(self.dest/"summary.csv", self.rows)
        if self.verbose:
            say(self.m.tag, self.split, len(self.rows), key, "NLL/top1/KL",
                round(nll,5), round(100*acc,3), round(kl,6))
        return row


def plan(L, tier):
    """Tier decisions depend only on elapsed runtime. Tier 0 is also the hold-out panel."""
    s = L//2
    wide, richest = tier >= 1, tier >= 2
    span = list(range(max(s+1, L-3), L+3))
    tight = [L-1, L, L+1]
    direct = sorted(set((span if wide else tight) + [L-2]) - {L})
    todo = []
    def add(op, name, start, times, *args):
        todo.append((op, str(name), start, times, args))
    add("ref", "native", -1, direct)
    for position, op in [(0, "scale"), (1, "second")]:
        for amp in (.5, 2.):
            add(op, amp, s, span if wide else tight, position, amp)
    for r in (2,1):
        k = L-r
        a0 = min(s, k-1)
        alpha = (k-a0)/(L-a0)
        prefix_steps = sorted(set((span if richest else ([L] if wide else [])) + [k]))
        add("pre", r, 0, prefix_steps, r)
        for op, name in (("last-update","1"), ("h-LoopCD","0.75"), ("z-LoopCD","0.75")):
            add(op, name, -1, [k])
        for a,b,op in [(alpha,alpha,"joint"), (alpha,1.,"joint"), (1.,alpha,"joint"),
                       (alpha,1.,"start")]:
            add(op, f"{a:.7f}-{b:.7f}", a0, [k], a,b,r)
        if wide:
            add("whole-step", f"{1/alpha:.7f}", a0, [k], alpha)
            if L == 8:  # pre-coda restoration distinguishes coda acceleration from core effects.
                add("restore", f"{alpha:.7f}-{alpha:.7f}", a0, [k], alpha,alpha,r)
    if wide:
        for delta in (1,2):
            for op, sign in (("future",1),("past",-1)):
                add(op, delta, s, span if richest else tight, s+sign*delta)
        for op, delta in [("scale-j",1), ("rotate",1), ("foreign",0), ("foreign",1)]:
            add(op, delta, s, tight if richest else [L-1], s+delta)
    if richest:
        for amp in (.25,.75,1.25,1.5):
            add("scale", amp, s, span, 0,amp)
        for mode in ("K", "V", "KV", "native"):
            add("pre-channel", mode, 0, [L-2], 2)
    return todo


def work(L, tier):
    todo = plan(L, tier)
    stop = max(max(times) for op, name, s, times, args in todo)
    reads = sum(len(times) for op, name, s, times, args in todo)
    steps = stop + sum(max(times)-s for op, name, s, times, args in todo if s >= 0)
    return dict(stop=stop, core_steps=steps, reads=1+reads)


def panel(m, q, dest, split, tier, verbose=True):
    """Direct Y/X, H^r and dilation. Each intervention reads only its own prefix."""
    t0 = time.monotonic()
    dest.mkdir(exist_ok=True, parents=True)
    offset = 4+int(split == "validation_bos")
    L = m.L
    todo, cost = plan(L, tier), work(L, tier)
    save(dest/"plan.json", dict(tier=tier, todo=todo,**cost, ids_sha=ids_sha(q),shape=list(q.shape),
                                first_ids=q[:,0].tolist(),targets_sha=ids_sha(q[:,offset+1:]),
                                offset=offset,scored_tokens=q.size(1)-1-offset, channels=SCORE_NAMES))
    z = m.trace(q, cost["stop"])
    t1 = time.monotonic()
    teacher = m.read(z[L])
    rec = Scores(m, q, teacher, dest, split, offset, verbose)
    t2 = time.monotonic()
    iso = m.trace(q[:,:1], cost["stop"])
    check = rec.sanity()
    check.update(pos0_trace_error=[maxrel(x, y[:,:1]) for x,y in zip(iso,z)])
    if split == "validation":
        u = q[:1,:17]
        check["unfused_error"] = maxrel(literal(m,u), teacher[:1,:u.size(1)])
    check["trajectory_ok"] = max(check["pos0_trace_error"]+[check.get("unfused_error",0)]) < .005
    if verbose:
        say(m.tag,split,"diagnostics",check)
    save(dest/"checks.json",check)
    foreign = m.trace(q.new_full((1,1), 17), L) if tier >= 1 else None
    h1final = m.read(z[1])
    pre, scaled, tables = {}, {}, None
    for op, name, start, times, args in todo:
        k = times[0]
        if op == "ref":
            for k in times:
                rec.add(z[k], op, name, k,start)
            continue
        if op in ("last-update","h-LoopCD","z-LoopCD"):
            if op == "last-update":
                x = z[k]+(L-k)*(z[k]-z[k-1])
            elif op == "h-LoopCD":
                x = z[k]+.75*(z[k]-z[1])
            else:
                x = m.read(z[k])
                x = x+.75*(x-h1final)
            rec.add(x, op, name, k,start, final=(op == "z-LoopCD"))
            continue
        if op == "restore":
            x,D = scaled[k]
            rec.add(x/D, op, name, k, start)
            continue
        if op == "pre-channel":
            r, = args
            if tables is None:
                tables = kv_tables(m, iso, k, r)
            x = mixed_readout(m, z[0], tables, name)
            if name in ("native","KV"):
                ref = z[k] if name == "native" else pre[r][k]
                check["outgoing_"+name+"_relative_error"] = maxrel(x[:,1:],m.read(ref)[:,1:])
                save(dest/"checks.json", check)
            rec.add(x,op,name,k,start,final=True)
            continue
        if op == "pre":
            r, = args
            x = graft(z[0],0,iso[r][:,0])
            pre[r] = [x]
        elif op in ("joint","start"):
            a,b,r = args
            x,D = dilate((z if op == "joint" else pre[r])[start],a,b)
        elif op == "whole-step":
            x = z[start]
        elif op in ("scale","second"):
            x = shift(z[start], *args)
        else:
            donor = foreign[args[0]][:,0].expand(len(q),-1) if op == "foreign" else iso[args[0]][:,0]
            x = graft(z[start],0,donor,{"scale-j":"radius","rotate":"direction"}.get(op,"state"))
        for j in range(start+1,max(times)+1):
            y = m.step(x)
            x = x+(y-x)/args[0] if op == "whole-step" else y
            if op == "pre":
                pre[r].append(x)
            if op == "joint" and a == b:
                scaled[k] = (x,D)
            if j in times:
                rec.add(x,op,name,j,start)
    require(len(rec.rows) == cost["reads"],"incomplete panel")
    timing = dict(trace=t1-t0, first_read=t2-t1, total=time.monotonic()-t0, **cost)
    save(dest/"timing.json",timing)
    return rec.rows, timing


def effects(rows, L):
    def val(method,name,k):
        matches = [r for r in rows if (r["method"],r["treatment"],r["k"]) == (method,str(name),k)]
        require(len(matches)==1, f"missing contrast: {method} {name} {k}")
        return matches[0]
    out = {}
    for op in ("scale","second"):
        a,b = L-1,L+1
        fast,slow = val(op,.5,a),val(op,2.,b)
        out[op] = dict(
            interaction_advantage=(val(op,2.,a)["nll"]-fast["nll"])-(slow["nll"]-val(op,.5,b)["nll"]),
            fast_gain=val("ref","native",a)["nll"]-fast["nll"],
            slow_gain=val("ref","native",b)["nll"]-slow["nll"],
            fast_top1_pp=fast["accuracy"]-val("ref","native",a)["accuracy"],
            slow_top1_pp=slow["accuracy"]-val("ref","native",b)["accuracy"])
    for r in (1,2):
        k = L-r
        h, native = val("pre",r,k), val("ref","native",k)
        out[f"H^{r}"] = dict(nll_gain=native["nll"]-h["nll"], top1_pp=h["accuracy"]-native["accuracy"],
                             kl_gain=native["kl"]-h["kl"],full_minus_short_nll=val("ref","native",L)["nll"]-h["nll"])
    return out


def units(m, tier, n):
    # Approximate single-layer equivalents. The full 250624 x 1536 unembedding is expensive.
    cost = work(m.L,tier)
    return (n/6)**.78 * (m.lead+cost["core_steps"]*m.core+cost["reads"]*(m.tail+19)+64)


def choose(m, seconds_first, left):
    # Measured 257 positions through the first half, then 3 x 257 through 1.5 L.
    s = m.L//2
    measured = ((m.lead+s*m.core)/3+(2*m.L-s)*m.core)
    per_unit = 1.25*seconds_first/measured
    # Prefer strong matched controls, then unrelated texts, then a richer validation sweep.
    for tier,n in [(2,6),(2,3),(2,2),(1,3),(1,2),(1,1),(0,2),(0,1),(0,0)]:
        expected = per_unit*(units(m,tier,6)+3*units(m,0,n))
        if expected < left or n == 0:
            return dict(tier=tier,n=n,expected=expected,remaining=left,seconds_first=seconds_first)


def run_model(tag, data, dest, deadline):
    dest.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix="ifm_weights_") as folder:
        m = load(tag,Path(folder),dest)
    say(tag,"loaded",m.lead,m.core,m.L,m.tail)
    now = time.monotonic()
    first(m,dest)
    elapsed = time.monotonic()-now
    policy = choose(m,elapsed,deadline-time.monotonic())
    say(tag,"time-based plan",policy)
    save(dest/"budget.json",policy)
    tier,n = policy["tier"],policy["n"]
    rows,timing = panel(m,data["validation"],dest/"validation","validation",tier)
    save(dest/"validation"/"effects.json",effects(rows,m.L))
    # Refine optional-panel estimate using actual full-context elapsed time only.
    remaining = deadline-time.monotonic()
    per_unit = timing["total"]/units(m,tier,6)
    best = next((b for b in (6,3,2,1,0) if 3.2*units(m,0,b)*per_unit < remaining or b==0),0)
    policy.update(holdout_n=best, seconds_validation=timing["total"], remaining_after_validation=remaining)
    save(dest/"budget.json",policy)
    say(tag,"fixed hold-out rows per group",best)
    if best:
        for split in ("test","news","validation_bos"):
            r,_ = panel(m,data[split][:best],dest/split,split,0)
            save(dest/split/"effects.json",effects(r,m.L))
    return dict(model=m.tag,validation_tier=tier,validation_rows=len(rows),holdout_n=best)


def summarize(dest):
    for filename in ("first","summary"):
        rows = []
        pattern = "*/first.csv" if filename == "first" else "*/*/summary.csv"
        for path in sorted(dest.glob(pattern)):
            with path.open(newline="") as f:
                for row in csv.DictReader(f):
                    if filename=="summary":
                        row["piece"] = str(path.parent.relative_to(dest)/row["piece"])
                    rows.append(row)
        rows_csv(dest/f"{filename}.csv",rows)
    save(dest/"sha256.json",{str(f.relative_to(dest)):sha(f) for f in sorted(dest.rglob("*"))
                           if f.is_file() and f.name not in ("sha256.json",) and f.suffix!=".writing"})


def tiny(tag, dtype):
    cfg = dict(model_dim=24,vocab_size=113,num_layers=28,head_dim=4,num_heads=6,num_kv_heads=2,
               ffn_hidden_dim=39,rmsnorm_eps=1e-6,rope_base=1e6)
    g = t.Generator().manual_seed(SEED)
    values = {key:.05*t.randn(shape,dtype=dtype,generator=g) for key,shape in shapes(cfg).items()}
    if dtype == t.float32:
        values = {k:v.bfloat16().float() for k,v in values.items()}
    return Model(tag,cfg,values.__getitem__,SPECS[tag][4:]),values


@t.inference_mode()
def self_test():
    # This branch runs only small matrices. Avoid OpenMP convoying on a busy shared host.
    t.set_num_threads(1)
    t.manual_seed(SEED)
    with tempfile.TemporaryDirectory() as folder:
        base = Path(folder)
        for tag in SPECS:
            for dtype,tol in [(t.float64,1e-10),(t.float32,.0004)]:
                m,raw = tiny(tag,dtype)
                q = t.randint(2,m.V,(2,17))
                z = m.trace(q,m.L)
                iso = m.trace(q[:,:1],m.L)
                ref = literal(m,q,raw)
                err = dict(unfused=maxrel(m.read(z[-1]),ref),
                           logits=maxrel(m.logits(m.read(z[-1])), ref@raw["output.output.weight"].T),
                           trajectory=max(maxrel(x,y[:,:1]) for x,y in zip(iso,z)))
                for r in (1,2):
                    k = m.L-r
                    tables = kv_tables(m,iso,k,r)
                    direct = graft(z[0],0,iso[r][:,0])
                    for j in range(k):
                        direct = m.step(direct)
                    via = mixed_readout(m,z[0],tables,"KV")
                    err["pre_KV"+str(r)] = maxrel(via[:,1:],m.read(direct)[:,1:])
                    err["pre_first"+str(r)] = maxrel(direct[:,:1],iso[m.L])
                    err["prefix_nochange"+str(r)] = maxrel(mixed_readout(m,z[0],tables,"native")[:,1:],
                                                           m.read(z[k])[:,1:])
                x = z[1]
                D = .45+1.25*t.rand((*x.shape[:2],1),dtype=dtype)
                a,b = D*x,x
                for _ in range(m.L-1):
                    a,b = m.step(a),m.step(b,rate=1/D)
                err["dilation"] = maxrel(a,D*b)
                err["coda_restored"] = maxrel(m.read(a/D),m.read(b))
                say("offline",tag,dtype,err)
                require(max(err.values()) < tol, "independent numerical check failed")
                if dtype != t.float64:
                    continue
                dest = base/tag
                dest.mkdir(parents=True,exist_ok=True)
                first(m,dest,16)
                for tier,split in [(2,"validation"), (1,"test"), (0,"validation_bos")]:
                    sample = q if split != "validation_bos" else F.pad(q,(1,0),value=BOS)
                    rows,_ = panel(m,sample,dest/split,split,tier,verbose=False)
                    effects(rows,m.L)
                    if split == "validation":
                        logits = m.logits(ref[:,4:-1])
                        logits0 = m.logits(m.read(z[m.L-2])[:,4:-1])
                        row = next(r for r in rows if r["k"] == m.L-2 and r["method"] == "ref")
                        stats = np.load(dest/split/row["piece"])["stats"][0]
                        gold = q[:,5:]
                        nll = F.cross_entropy(logits0.transpose(1,2),gold,reduction="none")
                        kl = F.kl_div(logits0.log_softmax(-1),logits.softmax(-1),reduction="none").sum(-1)
                        for i,truth in enumerate((logits.argmax(-1)==logits0.argmax(-1),logits0.argmax(-1)==gold,nll,kl)):
                            np.testing.assert_allclose(stats[:,:,i],truth.numpy(),atol=tol,rtol=tol)
                say("offline panels",tag,[work(m.L,tier) for tier in range(3)])
        summarize(base)
        require((base/"summary.csv").exists() and (base/"first.csv").exists(),"no aggregated output")
        say("self-test passed")


@t.inference_mode()
def main(check=False):
    versions = {k:importlib.metadata.version(k) for k in ("torch","numpy","pyarrow","tokenizers","requests","safetensors")}
    with tempfile.TemporaryDirectory(prefix="ifm_inputs_") as folder:
        tmp = Path(folder)
        data,info = prepare(tmp)
        if check:
            for tag in SPECS:
                cfg,meta = metadata(tag,tmp/tag)
                sizes = shapes(cfg)
                count = sum(math.prod(shape) for shape in sizes.values())
                require(len(sizes)==255 and count==1496667648, "wrong parameter count")
                idx = json.loads(fetch(root(tag)+"model.safetensors.index.json",tmp/tag/"index.json",
                                       INDEX_SHA,18205).read_bytes())
                require(set(idx["weight_map"])==set(sizes),"index mismatch")
                say("pinned metadata verified",tag,meta["revision"],len(sizes),count)
            say("input check passed, no model weights downloaded")
            return
    dest = Path("ifm_results")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("choose a fresh work directory to prevent mixing two runs")
    dest.mkdir(exist_ok=True)
    src = globals().get("__file__")
    save(dest/"run.json",dict(script_sha=sha(src) if src and Path(src).is_file() else None,
                              python=platform.python_version(),versions=versions,torch_threads=t.get_num_threads(),
                              torch_interop=t.get_num_interop_threads(),platform=platform.platform(),seed=SEED,
                              channels=SCORE_NAMES,tokenizer_sha=TOKEN_SHA,data=info,
                              model_sources={k:root(k) for k in SPECS},schedule=SPECS))
    status = {}
    for i,tag in enumerate(SPECS):
        try:
            now = time.monotonic()
            deadline = now+max(0,(T0+10300-now)/(len(SPECS)-i))
            status[tag] = dict(ok=True, **run_model(tag,data,dest/tag,deadline))
        except Exception as exc:
            traceback.print_exc()
            status[tag] = dict(ok=False,error=str(exc)[:400],kind=type(exc).__name__)
        gc.collect()
        status[tag]["elapsed_since_start"] = time.monotonic()-T0
        save(dest/"status.json",status)
        summarize(dest)
        say("status",status)
    require(any(item["ok"] for item in status.values()), "both jobs failed")
    if not all(item["ok"] for item in status.values()):
        say("PARTIAL RUN. Check status.json.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    elif "--check-inputs" in sys.argv:
        main(check=True)
    elif "--run" in sys.argv or Path("/kaggle/working").is_dir():
        main()
    else:
        raise SystemExit("Use --self-test, --check-inputs or --run")
