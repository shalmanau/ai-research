"""Check if candidate LAMBADA validation is disjoint from the discovery set.
No model execution. Download only small public validation/test files into memory.
"""
from pathlib import Path
import collections
import hashlib
import io
import re
import unicodedata as ud
import requests
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[1]
CID="5953bd97664b64b95754f299b2309ecfbfbe81b9"
OPEN="900124bf3b8235c6daf21033af9948b3f07346c4"
LINKS={
    key:f"https://huggingface.co/datasets/cimec/lambada/resolve/{CID}/plain_text/{key}-00000-of-00001.parquet"
    for key in ["validation","test"]
}
LINKS["open"]=f"https://huggingface.co/datasets/EleutherAI/lambada_openai/resolve/{OPEN}/default/test/default.parquet"


def read(key):
    source=ROOT/"cache/native/lambada.parquet"
    if key=="open" and source.is_file():
        blob=source.read_bytes()
    else:
        response=requests.get(LINKS[key],timeout=45)
        response.raise_for_status()
        blob=response.content
    assert len(blob)<3_000_000
    rows=pq.ParquetFile(io.BytesIO(blob)).read(use_threads=False).to_pylist()
    assert len(rows)==(4869 if key=="validation" else 5153)
    print(key,len(blob),hashlib.sha256(blob).hexdigest(),"rows",len(rows))
    return rows


def norm(s):
    return "".join(c for c in ud.normalize("NFKC",s).casefold() if c.isalnum())


def add(index,s):
    # Every consecutive 64 characters contain a complete 32-character aligned block.
    for i in range(0,len(s)-31,32):
        index[s[i:i+32]].append((s,i))


def overlap(index,s):
    for i in range(len(s)-31):
        for r,j in index.get(s[i:i+32],()):
            a=0
            while a<32 and i>a and j>a and s[i-a-1]==r[j-a-1]:
                a+=1
            if s[i+32:i+64-a]==r[j+32:j+64-a] and len(s)>=i+64-a:
                return True
    return False


def filtered(keep_out,ordered):
    test=collections.defaultdict(list)
    for r in keep_out:
        add(test,r)
    dev=collections.defaultdict(list)
    dropped_test=[]
    dropped_self=[]
    kept=[]
    for i,s in enumerate(ordered):
        if overlap(test,s):
            dropped_test.append(i)
        elif overlap(dev,s):
            dropped_self.append(i)
        else:
            kept.append(i)
            add(dev,s)
    print("drop test",len(dropped_test),"drop validation duplicate",len(dropped_self),"keep",len(kept))
    print("zero-based excluded indices",sorted(dropped_test+dropped_self))
    print("digest of retained rows (ASCII zero-based decimal indices, newline includes last)",
        hashlib.sha256("".join(str(i)+"\n" for i in kept).encode("ascii")).hexdigest())


def main():
    sets={}
    for key in ["open","test","validation"]:
        rows=read(key)
        strings=[s["text"] for s in rows]
        keys=[norm(s) for s in strings]
        sets[key]=keys
        words=[s.rstrip().rsplit(" ",1)[-1] for s in strings]
        print(key,"unique normalized",len(set(keys)),
              "ending spaces",sum(s!=s.rstrip() for s in strings),
              "non-word target",sum(not norm(s) for s in words),
              "uppercase initial",sum(s[:1].isupper() for s in words),
              "ends in punctuation",sum(bool(re.search(r"[^\w]$",s)) for s in words))
        if key!="open":
            print(key,"normalized exact overlap",len(set(keys)&set(sets["open"])),
                  "same row",sum(a==b for a,b in zip(keys,sets["open"])))
            print(key,"distinct domain labels",len({s["domain"] for s in rows}))
    for pair in [("open","test"),("test","validation"),("open","validation")]:
        seen=collections.defaultdict(list)
        for s in sets[pair[0]]:
            add(seen,s)
        print(*pair,"overlap >=64",sum(overlap(seen,r) for r in sets[pair[1]]))
    filtered(sets["test"]+sets["open"],sets["validation"])


if __name__=="__main__":
    main()
