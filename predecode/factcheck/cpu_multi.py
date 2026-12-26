"""Stand-alone, label-blind CPU panel for a private Kaggle Script or Linux host.

Six public models, up to three independent single-threaded CPU sessions at once
on Kaggle. Model and dataset payloads are SHA-256 verified before use. The only
output is a gzip archive of numeric scores, identifiers and technical metadata.
No labels are read in this program. Network access is required for public data,
checked model weights, tokenizers and any missing pinned Python dependencies.
"""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

BUNDLE = {
  "multi_files.json": [
    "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"
  ],
  "multi_worker.py": [
    "85c34a4746d1b877e5bdd29e6a9798fd3c70b62f4a32dc79686cf959607c4f09",
    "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"
  ]
}
PINS={"onnxruntime":"1.24.4","flatbuffers":"25.12.19","tokenizers":"0.22.2"}
ORDER=["wiki_minilm","qnli_electra","rte_deberta","mrpc_roberta","sst_distilbert","wiki_tinybert"]
KAGGLE=Path("/kaggle/working").is_dir()
ROOT=Path("/kaggle/working") if KAGGLE else Path(__file__).resolve().parent
OUT=ROOT if KAGGLE else ROOT/"cache"/"multi_output"
TEMP=Path("/kaggle/temp") if KAGGLE else ROOT/"cache"/"tmp"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def installed(k):
    try:
        return importlib.metadata.version(k)
    except importlib.metadata.PackageNotFoundError:
        return None


def prepare(folder):
    env=os.environ.copy()
    for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
        env[name]="1"
    env.update(TOKENIZERS_PARALLELISM="false",PYTHONDONTWRITEBYTECODE="1",
               TMPDIR=str(folder),XDG_CACHE_HOME=str(folder/"xdg"))
    if KAGGLE:
        dep=folder/"deps"
        missing=[f"{k}=={v}" for k,v in PINS.items() if installed(k)!=v]
        if missing:
            subprocess.run([sys.executable,"-m","pip","install","--no-deps","--no-cache-dir",
                            "--no-compile","--disable-pip-version-check","--target",str(dep),*missing],
                           cwd=folder,env=env,check=True)
        env["PYTHONPATH"]=str(dep)+os.pathsep+env.get("PYTHONPATH","")
    for filename,(expected,packed) in BUNDLE.items():
        b=zlib.decompress(base64.b64decode(packed))
        assert digest(b)==expected
        (folder/filename).write_bytes(b)
    return env


def run(key,folder,env,smoke):
    t=time.monotonic()
    print("Starting",key,flush=True)
    job=subprocess.run([sys.executable,"-B","-u","multi_worker.py",key,"smoke" if smoke else "full"],
                       cwd=folder,env=env,check=False)
    if job.returncode:
        return dict(error=int(job.returncode),wall=time.monotonic()-t)
    with gzip.open(folder/(key+".json.gz"),"rt",encoding="utf-8") as f:
        d=json.load(f)
    meta=d["metadata"]
    assert meta["worker_sha256"]==BUNDLE["multi_worker.py"][0]
    assert meta["manifest_sha256"]==BUNDLE["multi_files.json"][0]
    assert meta["model"]==key and meta["smoke"]==smoke
    assert all(meta["versions"][k]==v for k,v in PINS.items())
    return d


def main():
    if KAGGLE:
        selected,smoke,n_workers=ORDER,False,min(3,len(os.sched_getaffinity(0)))
    else:
        p=argparse.ArgumentParser(description=__doc__)
        p.add_argument("--model",nargs="+",choices=ORDER,default=ORDER)
        p.add_argument("--smoke",action="store_true",help="exercise first and last batches without storing output logits")
        args=p.parse_args()
        selected,smoke,n_workers=args.model,args.smoke,1
    assert BUNDLE
    OUT.mkdir(exist_ok=True,parents=True)
    TEMP.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    records={}
    mode="smoke" if smoke else "full"
    dest=OUT/("cpu_multi_smoke.json.gz" if smoke else "cpu_multi.json.gz")
    with tempfile.TemporaryDirectory(dir=TEMP,prefix="panel_") as folder:
        folder=Path(folder)
        env=prepare(folder)
        print("Workers",n_workers,"mode",mode,"manifest",BUNDLE["multi_files.json"][0],flush=True)
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            jobs={pool.submit(run,k,folder,env,smoke):k for k in selected}
            for job in as_completed(jobs):
                key=jobs[job]
                records[key]=job.result()
                output=dict(mode=mode,workers=n_workers,selected=selected,elapsed=time.monotonic()-t0,
                            hashes={k:v[0] for k,v in BUNDLE.items()},models=records)
                tmp=dest.with_suffix(".tmp")
                with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=5) as f:
                    json.dump(output,f,sort_keys=True,separators=(",",":"),allow_nan=False)
                tmp.replace(dest)
                print("Stored",key,len(records),"of",len(selected),"elapsed",round(output["elapsed"],1),flush=True)
    failures={k:v["error"] for k,v in records.items() if "error" in v}
    print("Completed",dest.name,digest(dest.read_bytes()),"failures",failures,flush=True)


if __name__=="__main__":
    main()
