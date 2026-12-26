import os,math,random,json,time,tempfile,hashlib,threading,concurrent.futures as cf,sys
from pathlib import Path
import numpy as np, requests,torch as t,torch.nn.functional as F,pyarrow.parquet as pq
from safetensors.torch import load_file
from tokenizers import Tokenizer
t.set_num_threads(2)
gpu=t.cuda.is_available()
dtype=t.float16 if gpu else t.float32
cache=Path('cache') if Path('cache').is_dir() else Path(tempfile.mkdtemp())
out=Path('data') if Path('data').is_dir() else Path('.')
smoke=bool(os.getenv('SMOKE'))
def fetch(url,local):
    p=cache/local
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return p
    for attempt in range(5):
        try:
            with requests.get('https://huggingface.co/'+url,timeout=140,stream=True) as r:
                r.raise_for_status()
                tmp=p.with_suffix('.partial'+str(threading.get_ident()))
                with tmp.open('wb') as f:
                    for part in r.iter_content(2**20):f.write(part)
                tmp.replace(p)
            return p
        except Exception as e:
            print('fetch retry',local,type(e).__name__,flush=True)
            if attempt==4:raise
            time.sleep(2**attempt)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sync():
    if gpu:t.cuda.synchronize()
def run_on_devices(worker,jobs):
    count=max(1,t.cuda.device_count())
    def work(i):
        if gpu:t.cuda.set_device(i)
        for j in jobs[i::count]:
            worker(j,'cuda:'+str(i) if gpu else 'cpu')
            if gpu:t.cuda.empty_cache()
    print('devices',count, t.__version__,t.cuda.get_device_name() if gpu else 'cpu',flush=True)
    with cf.ThreadPoolExecutor(count) as pool:list(pool.map(work,range(count)))

