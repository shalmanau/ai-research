"""Download pinned token IDs only. No raw texts in the public outputs, no remote model code."""
from pathlib import Path
import numpy as np,requests,os,json,time,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import pyarrow.parquet as pq
DS='azeeer/eagle3-qwen3-8b-trajectories-v1'
REV='93750ccc4ba1701c2ec6b75ca5e4c1a5d867daa6'
TAGS=('chat','math','code','stem')
CACHE=Path(os.environ.get('BY_DATA','/dev/shm/by'))
ALT='ablastvacant/soft-spec-decoding-qwen3-8b-answers'
ALTREV='f4491bd35a9b337269b40a63e82e3cd1eeb1eb8f'
def path(ds,rev,file):
    url=f'https://huggingface.co/datasets/{ds}/resolve/{rev}/{file}'
    dst=CACHE/ds/rev/file
    dst.parent.mkdir(exist_ok=True,parents=True)
    if not dst.exists():
        tmp=dst.with_suffix(dst.suffix+'.tmp')
        for k in range(5):
            try:
                with requests.get(url,timeout=(10,90),stream=True) as resp:
                    resp.raise_for_status()
                    with tmp.open('wb') as f:
                        for chunk in resp.iter_content(2**19):
                            f.write(chunk)
                            if f.tell()>64*2**20:raise ValueError('oversize')
                if dst.suffix=='.parquet':pq.ParquetFile(tmp)
                else:json.loads(tmp.read_bytes().splitlines()[0])
                tmp.replace(dst);break
            except Exception:
                if k==4:raise RuntimeError('failed '+file) from None
                time.sleep(2**k)
    return dst
def get(tag,part,n):
    if part=='alt':
        assert n==0
        return path(ALT,ALTREV,'q3_dev_'+tag+'_40_long.jsonl')
    split='train' if part=='bank' else 'validation'
    name=f'releases/r0002-100k/{tag}/{tag}-{n:05}/{split}.parquet'
    return path(DS,REV,name)
def files(part):
    shards={'dev':range(5),'held':range(5,25),'bank':range(2),'alt':range(1)}[part]
    return [(tag,part,n) for n in shards for tag in TAGS[:3 if part=='alt' else 4]]
def checksum(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**18),b''):h.update(b)
    return h.hexdigest()
def download(part):
    jobs=files(part)
    def single(a):
        p=get(*a)
        return str(p.relative_to(CACHE)),checksum(p)
    with ThreadPoolExecutor(4) as ex:rec=dict(ex.map(single,jobs))
    f=Path(f'guard/source-{part}.json')
    if f.exists():assert rec==json.loads(f.read_text())
    else:f.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    print(part,len(jobs),'shards SHA verified',flush=True)
def inspect():
    for k in ('dev','bank'):
        p=get('chat',k,0)
        q=pq.ParquetFile(p)
        print(k,q.metadata.num_rows)
        from collections import Counter
        r=next(q.iter_batches(batch_size=64,use_threads=False)).to_pylist()
        print('sizes',Counter((t['role'],t['subset_id']) for t in r).most_common(8))
        for t in r[:2]:
            a=np.asarray(t['input_ids'])
            b=np.asarray(t['loss_mask'])
            print((a.shape,a.dtype.name,b.shape,b.dtype.name),t['prompt_length'],t['seq_len'],np.unique(b,return_counts=True),np.flatnonzero(b)[:1],np.flatnonzero(b)[-1:],t['category'])
        print('metadata keys',list(r[0]['metadata'])[:10] if isinstance(r[0]['metadata'],dict) else type(r[0]['metadata']).__name__)
if __name__=='__main__':
    for s in sys.argv[1:]:
        if s=='inspect':inspect()
        else:download(s)
