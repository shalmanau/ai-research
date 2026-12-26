"""Public human text. Compute natural and prefix-only renamed cloze cases without hints."""
from common import *
import re,urllib.request
CBT='https://huggingface.co/datasets/cam-cst/cbt/resolve/72b5c46b1248e3316360f0f2f0b2c39e773b68e4/'
SQUAD='https://huggingface.co/datasets/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/'
def parquet(url,fn):
    import pyarrow as pa,pyarrow.parquet as pq
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    p=CACHE/fn
    if not p.exists():
        with urllib.request.urlopen(url,timeout=60) as r:
            data=r.read(30000000)
            assert len(data)<30000000 and data.startswith(b'PAR1') and data.endswith(b'PAR1')
            p.write_bytes(data)
    for b in pq.ParquetFile(p).iter_batches(256,use_threads=False):
        for row in b.to_pylist(): yield row
def show():
    for split in ['validation','test']:
        f='NE/'+split+'-00000-of-00001.parquet'
        p='NE-'+split+'.parquet'
        row=next(parquet(CBT+f,p))
        print(p,sha(CACHE/p),row.keys())
        if split=='validation': print(str(row)[:1050],row['question'])
    f='raw/test-00000-of-00001.parquet'
    p='books.parquet'
    print('books',[(r['title'],len(r['content'])) for r in parquet(CBT+f,p)])
if __name__=='__main__':show()
