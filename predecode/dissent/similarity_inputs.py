"""Public MTEB test sets. Cache raw files under data only. Freeze exact version digests."""
from pathlib import Path
import requests,hashlib,gzip,json,time
STORE=Path('data/sts');STORE.mkdir(parents=True,exist_ok=True)
LOCK=Path('compact_similarity_inputs.json')
NAMES=('sts-b','ar-ar','en-ar','en-de','en-en','en-tr','es-en','es-es','fr-en','it-en','ko-ko','nl-en')
def link(k):
 if k=='sts-b':name='stsbenchmark-sts/resolve/96943a16ea6a35129e253c659081cb59daf81b30/test.jsonl.gz'
 else:name=f'sts17-crosslingual-sts/resolve/bb1de64ee6fd9ccd66e0bdbadcafe990f652d887/test/{k}.jsonl.gz'
 return 'https://huggingface.co/datasets/mteb/'+name
def payload(k):
 dest=STORE/(k+'.jsonl.gz')
 if not dest.exists():
  for j in range(4):
   try:
    r=requests.get(link(k),timeout=45)
    if r.status_code==200:
     blob=r.content
     gzip.decompress(blob)
     dest.write_bytes(blob)
     break
   except requests.RequestException:pass
   time.sleep(2**j)
  else:raise RuntimeError('Pinned input unavailable: '+k)
 return dest.read_bytes()
def read():
 data={};meta={}
 for k in NAMES:
  blob=payload(k)
  rows=[json.loads(line) for line in gzip.decompress(blob).splitlines()]
  assert rows and all(isinstance(r['sentence1'],str) and isinstance(r['sentence2'],str) and 0<=float(r['score'])<=5 for r in rows)
  meta[k]=dict(link=link(k),sha256=hashlib.sha256(blob).hexdigest(),pairs=len(rows))
  data[k]=rows
 if LOCK.exists():assert meta==json.loads(LOCK.read_text())
 else:LOCK.write_text(json.dumps(meta,indent=2)+'\n')
 return data
if __name__=='__main__':print({k:len(v) for k,v in read().items()})
