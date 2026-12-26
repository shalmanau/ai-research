"""Reproduce the external BA input sets from public files in the local cache."""
import hashlib
import json
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]=os.environ["RAYON_NUM_THREADS"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from check_ba_box import HERE,CACHE,CK

PROJECT=HERE.parent
EXPECTED=HERE/"ba-transfer-inputs.json"
SEEDS=dict(books=206501,news=206502,ru=206503,noise=206504)
SOURCE={
    "books":(PROJECT.parent/"deeper/cache/book.parquet","text",
             "9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc"),
    "news":(PROJECT/"cache/w2-news.parquet","text",
            "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb"),
    "ru":(PROJECT/"cache/sber.parquet","context",
          "6a2617d1212cb32e26e5a19f95a3e36a9c89fca8e60f6bcc9fe363ea78610d6f")
}
TOKEN="6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def draw():
    tk=CK.parent/"tokenizer.json"
    assert sha(tk)==TOKEN
    tok=Tokenizer.from_file(str(tk))
    vocab=tok.get_vocab_size(with_added_tokens=False)
    def encode(s):
        return tok.encode(s,add_special_tokens=False).ids
    other=read(PROJECT/"ifmtest/confirm-inputs.json")
    def previous(tag):
        meta=read(PROJECT/("reports/native/long-data/"+tag+".json"))
        return {k for batch in meta["segments"] for k in batch["documents"]}
    raw={}
    for tag,(file,col,signature) in SOURCE.items():
        assert sha(file)==signature
        raw[tag]=pq.read_table(file,columns=[col],use_threads=False)[col].to_pylist()
    blocked={
        "books":previous("pg")|{r["row"] for r in other["books"]["docs"]},
        "ru":previous("ru"),
        "news":set(range(1024))|{r["row"] for r in other["news"]["docs"]},
    }
    inputs={};metadata={}
    for tag,seed in SEEDS.items():
        rng=np.random.default_rng(seed)
        records=[]
        if tag=="noise":
            q=rng.integers(0,vocab,size=(16,64),dtype=np.int64)
            records=[dict(row=i,offset=0) for i in range(len(q))]
        else:
            words=raw[tag];avoid=blocked[tag]
            seen_text=set();seen_prefix=set()
            if tag!="books":
                for i in sorted(avoid):
                    txt=words[i].strip()
                    if not txt:continue
                    seen_text.add(txt)
                    seen_prefix.add(tuple(encode(txt+"\n")[:64]))
            ids=[]
            for j in rng.permutation(len(words)):
                if j in avoid:continue
                txt=words[j]
                if tag=="books":
                    i=int(rng.integers(len(txt)//10,len(txt)*8//10+1))
                    while i<len(txt) and not txt[i].isspace():i+=1
                    while i<len(txt) and txt[i].isspace():i+=1
                    x=encode(txt[i:i+10000])
                    if len(x)<128:continue
                else:
                    txt=txt.strip()
                    if not txt or txt in seen_text:continue
                    x=encode(txt+"\n")
                    if len(x)<64:continue
                    i=0
                    seen_text.add(txt)
                if tuple(x[:64]) in seen_prefix:continue
                seen_prefix.add(tuple(x[:64]))
                ids.append(x[:64])
                records.append(dict(row=int(j),offset=i))
                if len(ids)==16:break
            q=np.array(ids,dtype=np.int64)
            assert all(a["row"] not in avoid for a in records)
        assert q.shape==(16,64) and q.min()>=0 and q.max()<vocab
        assert len({tuple(x) for x in q})==len(q)
        inputs[tag]=q
        metadata[tag]=dict(seed=seed,shape=list(q.shape),docs=records,token_sha=TOKEN,
                source_sha=SOURCE[tag][2] if tag in SOURCE else None,vocabulary=vocab,
                ids_sha=hashlib.sha256(q.astype("<i8").tobytes()).hexdigest())
    return inputs,metadata


if __name__=="__main__":
    q,info=draw()
    if EXPECTED.exists():
        assert info==read(EXPECTED)
    else:
        EXPECTED.write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    print("verified data",sha(EXPECTED))
    for k,item in info.items():print(k,item["shape"],item["ids_sha"])
