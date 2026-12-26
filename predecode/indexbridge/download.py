"""Public BEIR text benchmarks. Only the title, text, ID and qrel columns are read."""
import requests,hashlib,time,json
from pathlib import Path
DS={
 'scifact':('b3b5335604bf5ee3c4447671af975ea25143d4f5','2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029'),
 'nfcorpus':('b5026a0e96e8a7ac4f95f482a596389289d46269','a451b3b26d3ae1358f259c1a3a4dd61fcea35a65')}
def fetch(src,dest,sha=None):
 dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
 if not dest.exists():
  for i in range(5):
   try:
    with requests.get(src,stream=True,timeout=140) as r:
     r.raise_for_status()
     with dest.with_suffix('.partial').open('wb') as f:
      for chunk in r.iter_content(2**19):f.write(chunk)
    dest.with_suffix('.partial').replace(dest)
    break
   except Exception as e:
    if i==4:raise
    time.sleep(2**i)
 with dest.open('rb') as f:
  h=hashlib.sha256()
  while block:=f.read(2**19):h.update(block)
  actual=h.hexdigest()
 if sha and actual!=sha:raise ValueError('Digest mismatch for '+dest.name)
 return actual
def get_corpus(folder,task,hashes=None):
 out={}
 for part in ('corpus','queries','train','test'):
  rel=part in ('train','test')
  name=part+'.tsv' if rel else part+'/'+part+'-00000-of-00001.parquet'
  repo=task+('-qrels' if rel else '')
  key=task+'_'+part+Path(name).suffix
  out[key]=fetch('https://huggingface.co/datasets/BeIR/'+repo+'/resolve/'+DS[task][int(rel)]+'/'+name,folder/key,(hashes or {}).get(key))
 return out
if __name__=='__main__':
 report={}
 for task in DS:
  report.update(get_corpus(Path('corpus'),task))
  print(task,report,flush=True)
 Path('corpus/hashes.json').write_text(json.dumps(report,indent=2))
