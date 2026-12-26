"""Confirm H² at three recurrent passes in IFM Ouro on unseen texts.

Standalone Kaggle CPU script. No model code loaded from the network.
Disjoint WikiText-2 and AG News documents, 24 independent PG-19 test books.
Run --self-test offline, --check-inputs to fetch public inputs only, --run for all.
The prior job ifm_job.py and the statistical plan are in ifmtest/.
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


PG19 = (
    HF+"datasets/emozilla/pg19-test/resolve/c5e39bf32e33f9111323aa68d7d9000d22722035/"
    "data/test-00000-of-00001-29a571947c0b5ccc.parquet", 24874679,
    "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc")
SEEDS = dict(wiki=427903, news=427904, books=427905)
BATCH = dict(wiki=6, news=12, books=2, wiki_bos=6)
EXPECTED = {"calibration":"f588d64c84c24e79e092da36389487e03645c7b673552ef8e0591aad544bce39","wiki":"c3e91dcd60603a642c9bd7e7558d4a247e73a8c44a4625fe5ed7da4ba16beedd","wiki_bos":"b2726d32d4daabd2e9c078a285ef120009edcff6a651dafec63cc7a0fede16de","news":"57c4cdab1277d02df97010ab14296ab639d34b15f9fdae783601032b71b660c0","books":"c8c0b9468684389afa37b9b7c9a2cbe20227f80008906bba7cf5585a0cdb6c46"}


def confirmed_inputs(tmp, local=None):
    """Deterministic document draws with no text, targets or full token sequences in outputs."""
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    import re
    # The tokenizer is identical across both IFM revisions.
    fp=fetch(root("ouro")+"tokenizer/tokenizer.json",tmp/"tokenizer.json",TOKEN_SHA,20636512)
    tok=Tokenizer.from_file(str(fp))
    require((tok.get_vocab_size(),tok.get_vocab_size(False))==(250624,BASE_VOCAB),"vocabulary")
    require(tok.token_to_id("<|begin_of_text|>")==BOS and tok.token_to_id("<|endoftext|>")==EOS,"special IDs")
    def encode(txt):
        return tok.encode(txt,add_special_tokens=False).ids
    def rows(name):
        url,size,sha0=PG19 if name=="books" else DATA[name][:3]
        if local is None:
            path=fetch(url,tmp/(name+".parquet"),sha0,size)
        else:
            path=local[name]
            require(path.stat().st_size==size and sha(path)==sha0,"unverified local "+name)
        return pq.read_table(path,columns=["text"],use_threads=False)["text"].to_pylist()
    def first768(name,seq):
        ids=[]
        for i,s in enumerate(seq):
            if s.strip():
                ids+=encode(s.strip()+"\n")
                if len(ids)>=768:break
        require(ids_sha(ids[:768])==DATA[name][3],"original IFM data fingerprint "+name)
        return ids[:768],i+1
    def source(name,items,metadata,width):
        arr=np.array(items,dtype="<i8")
        count=36 if name=="news" else 24
        require(arr.shape==(count,width) and len(metadata)==count,name+" shapes")
        require(len(set(row["row"] for row in metadata))==len(metadata),name+" duplicate document")
        require(len(set(tuple(x) for x in arr))==len(arr),name+" repeated window")
        require(bool(((arr>=2)&(arr<BASE_VOCAB)).all()),"special ID in "+name)
        inputs[name]=t.as_tensor(arr)
        refs[name]=metadata
    inputs,refs={},{}
    q,_=first768("validation",rows("validation"))
    inputs["calibration"]=t.tensor(q[:128],dtype=t.long)[None]
    refs["calibration"]=[dict(row=0,offset=0)]
    wiki=rows("test")
    _,end=first768("test",wiki)
    titles=[i for i,s in enumerate(wiki) if re.fullmatch(r'=\s+[^=]+\s+=',s.strip())]
    require(len(titles)>27,"wiki headings")
    rng=np.random.default_rng(SEEDS["wiki"])
    items=[];meta=[]
    for j in rng.permutation(np.arange(2,len(titles))):
        i=titles[j];b=titles[j+1] if j+1<len(titles) else len(wiki)
        if i<end:continue
        x=[]
        for s in wiki[i+1:b]:
            if s.strip():x+=encode(s.strip()+"\n")
        if len(x)<192:continue
        k=int(rng.integers(32,len(x)-128+1))
        items.append(x[k:k+128]);meta.append(dict(row=i,end=b,offset=k))
        if len(items)==24:break
    source("wiki",items,meta,128)
    z=inputs["wiki"][:12]
    inputs["wiki_bos"]=t.cat([t.full((12,1),BOS,dtype=t.long),z],1)
    refs["wiki_bos"]=refs["wiki"][:12]
    news=rows("news")
    _,end=first768("news",news)
    excluded=max(512,end)
    rng=np.random.default_rng(SEEDS["news"])
    seen={s.strip() for s in news[:excluded]};prev=set()
    items=[];meta=[]
    for j in rng.permutation(np.arange(excluded,len(news))):
        s=news[j].strip()
        if not s or s in seen:continue
        x=encode(s+"\n")
        if len(x)<64 or tuple(x[:64]) in prev:continue
        seen.add(s);prev.add(tuple(x[:64]))
        items.append(x[:64]);meta.append(dict(row=int(j),offset=0))
        if len(items)==36:break
    source("news",items,meta,64)
    books=rows("books")
    require(len(books)==100,"pg19 count")
    rng=np.random.default_rng(SEEDS["books"])
    items=[];meta=[]
    for j in rng.permutation(len(books)):
        s=books[j]
        lower,upper=len(s)//10,len(s)*9//10
        if upper-lower<18000:continue
        k=int(rng.integers(lower,upper-12000+1))
        while k<upper and not s[k].isspace():k+=1
        while k<upper and s[k].isspace():k+=1
        right=min(k+12000,upper)
        x=encode(s[k:right])
        if len(x)<768:continue
        items.append(x[:512]);meta.append(dict(row=int(j),begin_char=k,end_char=right))
        if len(items)==24:break
    source("books",items,meta,512)
    records={}
    for name,q in inputs.items():
        off=5+int(name=="wiki_bos")
        first=ids_sha(q)
        require(not EXPECTED or first==EXPECTED[name],name+" input mismatch")
        records[name]=dict(shape=list(q.shape),offset=off-1,ids_sha=first,targets_sha=ids_sha(q[:,off:]),docs=refs[name])
        say("input",name,list(q.shape),first)
    require(records["wiki_bos"]["targets_sha"]==ids_sha(inputs["wiki"][:12,5:]),"BOS labels")
    return inputs,records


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
        angles = t.outer(t.arange(512, dtype=dtype), freq)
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


def literal(m, ids, raw=None, head=0, k=None):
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
    require(not len(m.p) and not len(m.c),'Ouro only')
    start = x.clone()
    schedule = list(m.r)*(head+(m.L if k is None else k))
    for index,j in enumerate(schedule):
        if head and index==head*m.core:
            x=t.cat([x[:,:1],start[:,1:]],1)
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


def tiny(tag, dtype):
    cfg = dict(model_dim=24,vocab_size=113,num_layers=28,head_dim=4,num_heads=6,num_kv_heads=2,
               ffn_hidden_dim=39,rmsnorm_eps=1e-6,rope_base=1e6)
    g = t.Generator().manual_seed(SEED)
    values = {key:.05*t.randn(shape,dtype=dtype,generator=g) for key,shape in shapes(cfg).items()}
    if dtype == t.float32:
        values = {k:v.bfloat16().float() for k,v in values.items()}
    return Model(tag,cfg,values.__getitem__,SPECS[tag][4:]),values


def sequence(m, h, count):
    for _ in range(count):
        h=m.step(h)
    return h


def tune_temperature(m,q):
    """Match the full distribution at fixed raw-3 and H²-3 on a separate validation prefix."""
    require(q.shape[0]==1,"one calibration row")
    h=m.enter(q)
    z=sequence(m,h,3)
    g=sequence(m,graft(h,0,sequence(m,h[:,:1],2)[:,0]),3)
    logits=lambda v:m.logits(m.read(v)[:,4:-1].flatten(0,1))
    full=logits(m.step(z)).softmax(-1)
    out={}
    for name,x in (("raw3",z),("H2",g)):
        values=logits(x)
        moment=float((full*values).sum(-1).double().mean())
        def derivative(b):
            return float(((values*b).softmax(-1)*values).sum(-1).double().mean())-moment
        lo,hi=.01,10.
        initial=(derivative(lo),derivative(hi))
        for _ in range(21):
            mid=(lo+hi)*.5
            if derivative(mid)<0:lo=mid
            else:hi=mid
        inv=(lo+hi)*.5
        out[name]=dict(inv=inv,temp=1./inv,initial=initial,final=derivative(inv))
    say("calibrated",out)
    return out


def make_bank(m,ids,kind,foreign=None,checks=False):
    """All interventions use current and earlier IDs only. Teacher is scored separately."""
    require(m.L==4 and len(m.r)==28 and not len(m.p) and not len(m.c),"wrong recurrence")
    bos=kind=="wiki_bos"
    short=kind in ("wiki","news")
    h=m.enter(ids)
    bank={};audit={}
    def add(key,v,normalized=False):
        require(key not in bank,key)
        bank[key]=v if normalized else m.read(v)
    # Native 4 is also the source of the partial-block baselines. Its output never enters H^r.
    z=[h]
    for _ in range(3):z.append(m.step(z[-1]))
    a=m.layer(z[-1],0)
    b=m.layers(a,range(1,7))
    goal=m.layers(b,range(7,28))
    add("full4",goal);add("raw3",z[3])
    add("last",z[3]+(z[3]-z[2]))
    if not bos:
        add("hiddenCD",z[3]+.75*(z[3]-z[1]))
        add("next1",a);add("next7",b)
        add("last1",m.layer(z[3],27))
    iso=m.trace(ids[:,:1],5)
    for r in (1,2,3):
        v=sequence(m,graft(h,0,iso[r][:,0]),3)
        add("H"+str(r),v)
        if r==2:
            add("H2at4",m.step(v))
            audit["first_trace"]=maxrel(v[:,:1],iso[5])
    if not bos:
        # Keep every position except the chosen recipient at its unmodified initialization.
        z1=sequence(m,h[:,:2],2)
        add("pos1",sequence(m,graft(h,1,z1[:,1]),3))
        if short:
            one=sequence(m,h[:,1:2],2)
            add("pos1iso",sequence(m,graft(h,1,one[:,0]),3))
            three=sequence(m,h[:,:4],2)
            add("pos3",sequence(m,graft(h,3,three[:,3]),3))
            for how in ("radius","direction"):
                add(how,sequence(m,graft(h,0,iso[2][:,0],how),3))
            donor=foreign if foreign is not None else m.trace(ids.new_full((1,1),17),2)[-1]
            add("foreign17",sequence(m,graft(h,0,donor[:,0]),3))
        tables=kv_tables(m,iso,3,2)
        for channel in ("K","V"):
            add(channel,mixed_readout(m,h,tables,channel),True)
        if checks:
            for channel,alias in (("native","raw3"),("KV","H2")):
                direct=mixed_readout(m,h,tables,channel)
                audit["alias_"+channel]=maxrel(direct[:,1:],bank[alias][:,1:])
    if checks:
        audit["trace"]=max(maxrel(a[:,:1],b) for a,b in zip(z+[goal],iso))
        take=ids[:1,:min(17,ids.shape[1])]
        audit["unfused"]=maxrel(literal(m,take),bank["full4"][:1,:take.shape[1]])
        audit["unfused_H2"]=maxrel(literal(m,take,head=2,k=3),bank["H2"][:1,:take.shape[1]])
    require(max(audit.values())<.005,"numerical control "+str(audit))
    return bank,audit


def measure(m,ids,offset,bank,temperature,chunk=96):
    gold=ids[:,offset+1:].reshape(-1)
    shifted=ids[:,offset+1:].roll(31 % (ids.shape[1]-offset-1),dims=1).reshape(-1)
    names=list(bank)+["raw3_T","H2_T"]
    states={key:v[:,offset:-1].flatten(0,1) for key,v in bank.items()}
    y=np.empty((len(names),len(gold),4),dtype="<f4")
    checks=dict(shuffle31=0.,full_ce_err=0.)
    for start in range(0,len(gold),chunk):
        sl=slice(start,start+chunk)
        logt=m.logits(states["full4"][sl])
        ref=logt.log_softmax(-1)
        prob=ref.exp()
        best=logt.argmax(-1)
        checks["shuffle31"]+=float(-ref.gather(1,shifted[sl,None]).double().sum())/len(gold)
        err=float((F.cross_entropy(logt,gold[sl],reduction="none")+ref.gather(1,gold[sl,None])[:,0]).abs().max())
        checks["full_ce_err"]=max(checks["full_ce_err"],err)
        def record(key,out,pred):
            kl=(prob*(ref-out)).sum(-1)
            nll=-out.gather(1,gold[sl,None])[:,0]
            vals=t.stack([pred==best,pred==gold[sl],nll,kl],-1)
            y[names.index(key),sl]=vals.detach().numpy()
        for key,z in states.items():
            if key=="full4":
                record(key,ref,best)
                continue
            raw=m.logits(z[sl])
            pred=raw.argmax(-1)
            record(key,raw.log_softmax(-1),pred)
            if key in temperature:
                # A strictly positive inverse temperature leaves the exact argmax unchanged.
                inv=temperature[key]["inv"]
                require(np.isfinite(inv) and inv>0,"invalid temperature")
                record(key+"_T",(raw*inv).log_softmax(-1),pred)
    require(np.isfinite(y).all() and y[:,:,3].min()>-.00015 and checks["full_ce_err"]<.0002,"metric check")
    require((y[0,:,3]==0).all() and (y[0,:,0]==1).all(),"full alias")
    return names,y.reshape(len(names),len(ids),-1,4),checks


def evalset(m,q,kind,temperature,dest,batch,foreign=None,testing=False):
    offset=4+int(kind=="wiki_bos")
    out=[];audit=[];tic=time.monotonic()
    keys=None
    for j in range(0,len(q),batch):
        sample=q[j:j+batch]
        codes,checks=make_bank(m,sample,kind,foreign,j==0)
        names,stats,metrics=measure(m,sample,offset,codes,temperature,chunk=13 if testing else 96)
        if keys is None:keys=names
        require(keys==names,"different interventions per batch")
        out.append(stats);audit.append(dict(rows=len(sample),begin=j,**checks,**metrics))
        integrated=np.concatenate(out,axis=1)
        tmp=dest/(kind+".writing")
        with tmp.open("wb") as file:
            np.savez_compressed(file,methods=np.array(keys),stats=integrated,offset=offset,
                                ids_sha=ids_sha(q),targets_sha=ids_sha(q[:,offset+1:]),
                                channels=np.array(SCORE_NAMES))
        tmp.replace(dest/(kind+".npz"))
        say(kind,"rows",integrated.shape[1],"of",len(q),"elapsed",round(time.monotonic()-tic,2))
        del codes
    require(integrated.shape==(len(keys),len(q),q.shape[1]-offset-1,4),"shape")
    shuffle=sum(r["shuffle31"]*r["rows"] for r in audit)/len(q)
    records=[]
    for key,mat in zip(keys,integrated):
        metrics=mat.astype("d").mean((0,1))
        agree,accuracy,nll,kl=metrics
        row=dict(split=kind,method=key,documents=len(q),scored=mat.shape[0]*mat.shape[1],
            nll=nll,kl=kl,accuracy=accuracy*100,agree=agree*100)
        records.append(row)
        say(kind,key,"NLL",round(nll,5),"top1",round(100*accuracy,3),"KL",round(kl,6))
    if not testing:
        require(records[0]["nll"]<min(shuffle,math.log(m.V)),"NLL sanity failed "+kind)
    return records,dict(audit=audit,shuffle31=shuffle,elapsed=time.monotonic()-tic)


def manifest(dest):
    save(dest/"sha256.json",{f.name:sha(f) for f in sorted(dest.iterdir())
         if f.is_file() and f.name!="sha256.json" and f.suffix!=".writing"})


@t.inference_mode()
def confirm_test():
    t.set_num_threads(1)
    rng=np.random.default_rng(864298)
    with tempfile.TemporaryDirectory(prefix="ifm3_unit_") as folder:
        root=Path(folder)
        for dtype,tol in [(t.float64,1.e-10),(t.float32,.0003)]:
            m,raw=tiny("ouro",dtype)
            dev=t.as_tensor(rng.integers(2,103,(1,41)),dtype=t.long)
            temp=tune_temperature(m,dev)
            foreign=m.trace(t.tensor([[17]]),2)[-1]
            for kind,T,B in [("wiki",33,3),("books",512,1),("wiki_bos",34,2),("news",64,2)]:
                q=t.as_tensor(rng.integers(2,103,(B,T)),dtype=t.long)
                offset=4+int(kind=="wiki_bos")
                if kind=="wiki_bos":q[:,0]=BOS
                bank,test=make_bank(m,q,kind,foreign,True)
                ref=literal(m,q[:,:17],raw)
                h2=literal(m,q[:,:17],raw,head=2,k=3)
                for key,expected in [("full4",ref),("H2",h2)]:
                    a=bank[key][:,:17]
                    require(maxrel(a,expected)<tol,"independent "+key)
                q2=q.clone()
                q2[:,-3:]=(q2[:,-3:]+1)%m.V
                changed,_=make_bank(m,q2,kind,foreign)
                for key in bank:
                    require(maxrel(changed[key][:,:-3],bank[key][:,:-3])<tol,"future leak "+key)
                names,stats,_=measure(m,q,offset,bank,temp,chunk=13)
                teacher=m.logits(bank["full4"][:,offset:-1])
                for i,key in enumerate(names):
                    base=key.removesuffix("_T")
                    values=m.logits(bank[base][:,offset:-1])
                    if key.endswith("_T"):values*=temp[base]["inv"]
                    gold=q[:,offset+1:]
                    nll=F.cross_entropy(values.transpose(1,2),gold,reduction="none")
                    kl=F.kl_div(values.log_softmax(-1),teacher.softmax(-1),reduction="none").sum(-1)
                    pred=values.argmax(-1)
                    for j,target in enumerate((pred==teacher.argmax(-1),pred==gold,nll,kl)):
                        np.testing.assert_allclose(stats[i,:,:,j],target.numpy(),rtol=3.e-4,atol=3.e-4)
                if T<65:
                    rows,audit=evalset(m,q,kind,temp,root,1,foreign,True)
                    with np.load(root/(kind+".npz"),allow_pickle=False) as archive:
                        assert archive["methods"].tolist()==names
                        np.testing.assert_allclose(archive["stats"],stats,rtol=.0003,atol=.0003)
                say("passed",kind,dtype,"methods",len(names),"max error",max(test.values()))
            x=sequence(m,m.enter(dev),3)
            z=m.step(x)
            require(maxrel(z,m.layers(m.layers(x,range(7)),range(7,28)))<tol,"partial fourth")
        manifest(root)
        for name,digest in json.loads((root/"sha256.json").read_text()).items():
            require(sha(root/name)==digest,name)
    say("all confirm tests passed")


@t.inference_mode()
def confirm(check=False):
    with tempfile.TemporaryDirectory(prefix="ifm3_input_") as folder:
        tmp=Path(folder)
        data,info=confirmed_inputs(tmp)
        if check:
            cfg,meta=metadata("ouro",tmp/"ouro")
            require(sum(math.prod(s) for s in shapes(cfg).values())==1496667648,"size")
            say("input and metadata checks passed with no weights")
            return
    dest=Path("ifm3_results")
    dest.mkdir(exist_ok=True)
    require(not any(dest.iterdir()),"please use an empty output directory")
    src=globals().get("__file__")
    versions={k:importlib.metadata.version(k) for k in ("torch","numpy","pyarrow","tokenizers","requests","safetensors")}
    save(dest/"run.json",dict(script_sha=sha(src) if src and Path(src).is_file() else None,
           python=platform.python_version(),versions=versions,threads=t.get_num_threads(),
           interop=t.get_num_interop_threads(),platform=platform.platform(),seeds=SEEDS,batch=BATCH,
           tokenizer_sha=TOKEN_SHA,data=info,files=dict(books=PG19,**DATA),channels=SCORE_NAMES,
           model_source=root("ouro"),schedule=SPECS["ouro"],xllm=XLLM))
    with tempfile.TemporaryDirectory(prefix="ifm3_model_") as folder:
        m=load("ouro",Path(folder),dest)
    say("IFM Ouro loaded, FP32 CPU 3 threads")
    temp=tune_temperature(m,data["calibration"])
    save(dest/"temperature.json",temp)
    foreign=m.trace(t.tensor([[17]]),2)[-1]
    rows=[];checks={}
    for kind in ("wiki","books","news","wiki_bos"):
        r,a=evalset(m,data[kind],kind,temp,dest,BATCH[kind],foreign)
        rows+=r;checks[kind]=a
        rows_csv(dest/"summary.csv",rows)
        save(dest/"checks.json",checks)
        save(dest/"status.json",dict(completed=list(checks),ok=len(checks)==4,elapsed=time.monotonic()-T0))
        manifest(dest)
    say("complete",len(rows),"methods by split")


if __name__=="__main__":
    if "--self-test" in sys.argv:
        confirm_test()
    elif "--check-inputs" in sys.argv:
        confirm(check=True)
    elif "--run" in sys.argv or Path("/kaggle/working").is_dir():
        confirm()
    else:
        print("Use --self-test, --check-inputs or --run. No arguments required on Kaggle CPU.")
