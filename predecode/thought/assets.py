"""Pinned model and dataset files for a test of the value of more thinking."""
import os,sys,json,hashlib,time,tempfile,math,random,requests,os.path
from pathlib import Path
import numpy as np
MODELS={
 '14': ('ByteDance/Ouro-1.4B-Thinking','3aaa2224253a92ca45cf2e3d427c360e1ef9c93d','6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb'),
 '26': ('ByteDance/Ouro-2.6B-Thinking','f1edd81e7ac41355db670500ceaf204e0f73af68','c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080')}
DS={
 'gsm':('openai/gsm8k','740312add88f781978c0658806c59bc2815b9866','main'),
 'arc':('allenai/ai2_arc','210d026faf9955653af8916fad021475a3f00453','ARC-Challenge'),
 'svamp':('ChilleD/SVAMP','5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef','data')}
def file_sha(p):
    state=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(2**22),b''):state.update(chunk)
    return state.hexdigest()
def receive(url,p,expected=None):
    if p.is_file():
        if not expected or file_sha(p)==expected:return p
        raise RuntimeError('cached file mismatch '+p.name)
    p.parent.mkdir(parents=True,exist_ok=True)
    part=p.with_suffix(p.suffix+'.part')
    for attempt in range(5):
        try:
            n=part.stat().st_size if part.is_file() else 0
            with requests.get(url,headers={'Range':f'bytes={n}-'} if n else {},stream=True,timeout=(12,110)) as r:
                r.raise_for_status()
                if r.status_code==206: assert r.headers.get('Content-Range','').startswith('bytes %d-'%n)
                with open(part,'ab' if r.status_code==206 else 'wb') as f:
                    for b in r.iter_content(2**20):f.write(b)
            if expected:assert file_sha(part)==expected
            part.replace(p)
            print('downloaded',p.name,p.stat().st_size,flush=True)
            return p
        except Exception as exc:
            print('retry',p.name,type(exc).__name__,attempt,flush=True)
            if attempt==4:raise RuntimeError('asset '+p.name+' unavailable') from None
            time.sleep(2**attempt)
def getmodel(base,tag='14',weights=True):
    model,revision,expected=MODELS[tag]
    url=f'https://huggingface.co/{model}/resolve/{revision}/'
    folder=Path(base)/('ouro-'+tag)
    for f in ('config.json','tokenizer_config.json','tokenizer.json'):
        receive(url+f,folder/f)
    if weights:receive(url+'model.safetensors',folder/'model.safetensors',expected)
    return folder
def dataset_file(base,domain,split):
    ds,rev,sub=DS[domain]
    return receive(f'https://huggingface.co/datasets/{ds}/resolve/{rev}/{sub}/{split}-00000-of-00001.parquet',Path(base)/f'{domain}-{split}.parquet')
