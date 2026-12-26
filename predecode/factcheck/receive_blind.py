"""Validate score-only transfer. Never executes code from an external result."""
import argparse
import gzip
import json
import math
from pathlib import Path
from blind_worker import sha,fingerprint,TINY_COLS,NLI_COLS
from bundle_kaggle import FILES
from corpus import CACHE
from extract import selection,path

def verify(src):
    meta=json.loads((src/"factcheck_manifest.json").read_text())
    obj=src/"factcheck_blind.jsonl.gz"
    if meta["source_hashes"]!={k:sha(k) for k in FILES} or meta["idf_hash"]!=sha(CACHE/"idf.json"):
        raise ValueError("Source or frozen IDF mismatch")
    if meta["score_hash"]!=sha(obj) or meta["bytes"]!=obj.stat().st_size:
        raise ValueError("Output digest mismatch")
    rows={}
    with gzip.open(obj,"rt",encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            key=(r["phase"],r["split"],r["source"])
            if key in rows:
                raise ValueError("Repeated source")
            rows[key]=r
    err={"nli":[],"tiny":[]}
    for x in selection("dev",1):
        for phase in ("nli","tiny"):
            remote=rows[phase,"dev",x["source"]]
            if remote["signature"]!=fingerprint(x):
                raise ValueError("Dev inputs differ")
            with gzip.open(path(phase,"dev",x["source"]),"rt",encoding="utf-8") as f:
                local=json.load(f)
            for record,r in zip(local,remote["scores"],strict=True):
                if phase=="nli":
                    expected=[record[1][k] for k in NLI_COLS]
                    observed=r[2:]
                    uid=record[0]["uid"]
                else:
                    expected=[record[k] for k in TINY_COLS[:3]]
                    observed=r[1:4]
                    uid=record["uid"]
                if r[0]!=uid:
                    raise ValueError("Anchor UID mismatch")
                err[phase].extend(abs(i-j) for i,j in zip(expected,observed,strict=True))
    for phase,delta in err.items():
        print(f"{phase} anchors: {len(delta)}, mean absolute deviation {sum(delta)/len(delta):.6g}, max {max(delta):.6g}")
        if not all(math.isfinite(v) for v in delta) or max(delta)>.02 or sum(delta)/len(delta)>.002:
            raise ValueError("CPU calibration or model output differs materially; do not merge")
    return meta,rows

def staged_records(rows):
    for split in ("ragtest","franktest"):
        for x in selection(split):
            source=x["source"]
            with gzip.open(path("lex",split,source),"rt",encoding="utf-8") as f:
                lexical=json.load(f)
            for phase in ("nli","tiny"):
                r=rows[phase,split,source]
                if r["signature"]!=fingerprint(x):
                    raise ValueError("Source fingerprint mismatch")
                result=[]
                for (m,d),v in zip(lexical,r["scores"],strict=True):
                    if v[0]!=m["uid"] or not all(isinstance(z,(int,float)) and math.isfinite(z) for z in v[1:]):
                        raise ValueError("Unexpected sentence key or value")
                    if phase=="nli":
                        if v[1] not in (0,1,2) or not all(-1<=z<=1 for z in v[2:]):
                            raise ValueError("Invalid NLI values")
                        m["nli_witness"]=int(v[1])
                        d.update(zip(NLI_COLS,v[2:],strict=True))
                        result.append([m,d])
                    else:
                        if not all(0<=z<=1 for z in v[1:4]) or not 1<=v[-1]<=4096:
                            raise ValueError("Invalid TinyLettuce values")
                        result.append(dict(zip(["uid",*TINY_COLS],v,strict=True)))
                dest=path(phase,split,source)
                profile={k:r["profile"][k] for k in ("answers","sentences","cpu","wall","rss")}
                if phase=="nli":
                    profile.update({k:r["profile"][k] for k in ("nli_pairs","nli_truncated")})
                if not all(isinstance(z,(int,float)) and math.isfinite(z) and z>=0 for z in profile.values()):
                    raise ValueError("Invalid timing")
                yield dest,result,profile

def receive(src,install=False):
    meta,rows=verify(src)
    if not install:
        print("Verified",meta["mode"],"bundle. No test cache modified.")
        return
    from experiment import check_lock
    check_lock()
    if meta["mode"]!="full":
        raise ValueError("An anchor-only run cannot be imported")
    jobs=list(staged_records(rows))
    if len(jobs)!=2*(300+338) or len(rows)!=len(jobs)+4:
        raise ValueError("Expected 638 held-out documents and two local anchors, both detectors")
    if any(dest.exists() for dest,_,_ in jobs):
        raise FileExistsError("Refusing to overwrite an existing inference run")
    for dest,result,profile in jobs:
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix(".tmp")
        with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=2) as f:
            json.dump(result,f,separators=(",",":"))
        dest.with_suffix(".timing").write_text(json.dumps(profile))
        tmp.replace(dest)
    (CACHE/"kaggle_runtime.json").write_text(json.dumps(meta,indent=2))
    print("Imported",len(jobs),"unlabeled detector/source pairs and restored local annotations")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--install",action="store_true")
    args=parser.parse_args()
    receive(args.folder,args.install)
