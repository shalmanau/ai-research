"""Record one ballot, tied to the exact sheet seen by its evaluator."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import os

DOMAIN="ai-hypotheses-round01"
def sha(data):
    return hashlib.sha256(data).hexdigest()

def packet(folder):
    return {f:sha((folder/f).read_bytes()) for f in ["question.txt","sheet.txt"]}

def body(folder,raw):
    return json.dumps([packet(folder),sha(raw)],sort_keys=True).encode()

def need(value, message):
    if not value:
        raise ValueError(message)

def check(sheet, raw):
    codes=re.findall(r"^\[([A-Z][0-9]{3})\]",sheet,flags=re.M)
    need(len(codes)==len(set(codes))==50,"sheet size")
    record=json.loads(raw)
    need(set(record)==set("order reason rule risk take".split()),"fields")
    ordered=record["order"].split()
    if sorted(ordered)!=sorted(codes):
        print("Missing codes",sorted(set(codes)-set(ordered)))
        print("Check these codes",sorted(x for x in set(ordered) if x not in codes or ordered.count(x)>1))
        raise ValueError("Check transcription")
    need(type(record["take"]) is bool,"take should be boolean")
    need(isinstance(record["reason"],dict) and set(ordered[:5])==set(record["reason"]),"reason keys")
    for x in [record["risk"],record["rule"],*record["reason"].values()]:
        need(isinstance(x,str) and x.strip(),"missing text")
    return record

if __name__=="__main__":
    os.umask(0o077)
    here=Path(".")
    raw=Path("answer.json").read_bytes()
    record=check(Path("sheet.txt").read_text(),raw)
    need(not Path("answer.sig").exists(),"Already submitted")
    if not Path(".voter").exists():
        subprocess.run(["ssh-keygen","-q","-t","ed25519","-C","ballot","-N","","-f",".voter"],check=True)
    signed=subprocess.run(["ssh-keygen","-Y","sign","-q","-n",DOMAIN,"-f",".voter"],input=body(here,raw),stdout=subprocess.PIPE,check=True)
    with open("answer.sig","xb") as f:
        f.write(signed.stdout)
    print("OK",record["order"].split()[:5],sha(raw))
