"""Reproduce the anonymous sheets from the locked seed and cards. Python 3.12."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import secrets
from seal import sha

ROOT=Path(__file__).resolve().parent

def make(seed):
    cards=json.loads((ROOT/"cards.json").read_text())
    assert len(cards)==len({t["id"] for t in cards})==50
    rng=random.Random(seed)
    rng.shuffle(cards)
    batches=[[[] for _ in range(10)] for _ in range(5)]
    # Each item visits all five distances from an edge and its mirror.
    for index,c in enumerate(cards):
        for j in range(5):
            d=(index//10+j)%5
            decile=d if (index%10+j)%10 < 5 else 9-d
            batches[j][decile].append(c)
    sheets=[]
    for batch in batches:
        for chunk in batch:
            assert len(chunk)==5
            rng.shuffle(chunk)
        order=sum(batch,[])
        sheets.extend([order,order[::-1]])
    rng.shuffle(sheets)
    pool=[f"{l}{n:03}" for l in "ABCDEFGHJKLMNPQRSTUVWXYZ" for n in range(1000)]
    rng.shuffle(pool)
    result=[]
    for sheet in sheets:
        box="desk_"+format(rng.getrandbits(32),"08x")
        keys={pool.pop():card["id"] for card in sheet}
        text="".join(f"[{code}]\n{card['hypothesis']}\n{card['test']}\n\n" for code,card in zip(keys,sheet))
        result.append((box,keys,text))
    for c in cards:
        pos=[list(keys.values()).index(c["id"]) for _,keys,_ in result]
        assert sorted(x//5 for x in pos)==list(range(10)) and sum(pos)==245
    return result

def freeze():
    seed=secrets.token_hex(16)
    data=make(seed)
    frozen={"seed":seed,"files":{},"sheets":[]}
    for path in ["cards.json","sources.json","screening.md","question.txt","dispatch.txt","seal.py","protocol.md","prepare.py"]:
        frozen["files"][path]=sha((ROOT/path).read_bytes())
    for i,(box,keys,text) in enumerate(data):
        frozen["sheets"].append({"judge":f"J{i+1:02}","box":box,"codes":keys,"hash":sha(text.encode())})
    with (ROOT/"lock.json").open("x") as f:
        json.dump(frozen,f,ensure_ascii=False,indent=2)
        f.write("\n")

def sheets():
    frozen=json.loads((ROOT/"lock.json").read_text())
    for path,h in frozen["files"].items():
        if sha((ROOT/path).read_bytes())!=h:
            raise ValueError(f"Changed file {path}")
    for meta,(box,keys,text) in zip(frozen["sheets"],make(frozen["seed"]),strict=True):
        if box!=meta["box"] or list(keys.items())!=list(meta["codes"].items()) or sha(text.encode())!=meta["hash"]:
            raise ValueError("Changed sheet")
        yield meta,text

if __name__=="__main__":
    if sys.argv[1:]==["--freeze"]:
        freeze()
    for meta,text in sheets():
        print(meta["judge"],meta["box"],meta["hash"][:12])
        if sys.argv[1:]==["--freeze"]:
            p=Path("/workspace")/meta["box"]
            p.mkdir(mode=0o700)
            for name in ("question.txt","seal.py"):
                shutil.copyfile(ROOT/name,p/name)
            (p/"sheet.txt").write_text(text)
