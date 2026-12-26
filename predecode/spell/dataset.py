"""Fetch only open corpora, never republish raw learner writing."""
from pathlib import Path
import numpy as np, requests,hashlib,time,tarfile,itertools,re,gzip,json,os
import pyarrow.parquet as pq
cache=Path('cache/spell')
files={
 'github.parquet':('https://huggingface.co/datasets/chirunder/github_typo_corrections/resolve/57d581ff2bb13cec9c7d56d71f27d40319446c59/data/train-00000-of-00001-aeb59e07ad0a4436.parquet',''),
 'fce':('https://www.cl.cam.ac.uk/research/nl/bea2019st/data/fce_v2.1.bea19.tar.gz',''),
 'bea2019':('https://www.cl.cam.ac.uk/research/nl/bea2019st/data/wi+locness_v2.1.bea19.tar.gz','d5cbf68cda3da0c3af69dd672614d07287bfe996b87da0c75051d5349d76c666'),
 'wiki':('https://www.dcs.bbk.ac.uk/~ROGER/wikipedia.dat','061ec33aa12a4aea718a7bb121360812c8348770833e730124af1eecdc2cd380'),
 'aspell':('https://www.dcs.bbk.ac.uk/~ROGER/aspell.dat','0198fa5c343f82f0541ae39a0116b534e14bfadc54144377cadee2bd6d288988'),
 'github.gz':('https://github-typo-corpus.s3.amazonaws.com/data/github-typo-corpus.v1.0.0.jsonl.gz',''),
 'news.parquet':('https://huggingface.co/datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/train-00000-of-00001.parquet',''),
 'train.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet',''),
 'valid.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/validation-00000-of-00001.parquet',''),
 'wt103.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/train-00000-of-00002.parquet','')}
def sha(f):
    with open(f,'rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()
def get(name):
    cache.mkdir(parents=True,exist_ok=True)
    file=cache/name
    url,expected=files[name]
    if not file.exists():
        for i in range(5):
            try:
                local=Path(str(file)+f'.{os.getpid()}.part')
                with requests.get(url,timeout=140,stream=True) as resp:
                    resp.raise_for_status()
                    with local.open('wb') as stream:
                        for chunk in resp.iter_content(2**20):stream.write(chunk)
                if expected:assert sha(local)==expected
                local.replace(file)
                break
            except Exception:
                if i==4:raise
                time.sleep(i+1)
    if expected:assert sha(file)==expected
    return file
def plain(s):
    return re.sub('[^a-z]+',' ',s.lower()).strip()
def alphabet(s):
    # 0 = empty bridge, 1..26 letters, 27 = space.
    x=np.frombuffer(s.encode('ascii'),dtype=np.uint8)
    return np.where(x==32,27,x-96).astype('uint8')
def stream(split):
    if (cache/(split+'.bin')).exists():return np.fromfile(cache/(split+'.bin'),dtype='uint8')
    f=get(split+'.parquet')
    raw=[]
    for batch in pq.ParquetFile(f).iter_batches(batch_size=2048,columns=['text']):
        raw.append(plain(' '.join(batch[0].to_pylist())))
    x=alphabet(' '.join(raw))
    assert x.min()==1 and x.max()==27
    x.tofile(cache/(split+'.bin'))
    return x
if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        path=get(name)
        print(name,path.stat().st_size,sha(path),flush=True)
        if name.endswith('.parquet') and name!='github.parquet':
            x=stream(name.split('.')[0]);print('chars',len(x),hashlib.sha256(x.tobytes()).hexdigest(),flush=True)
