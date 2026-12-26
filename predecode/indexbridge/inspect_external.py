"""Public schemas and integrity metadata only, no text displayed or persisted."""
import requests,hashlib,time,json
import pyarrow as pa,pyarrow.parquet as pq
from pathlib import Path
src={
 'scidocs':('BeIR/scidocs','acebceec772628c6679d76d6cff30ad517d17f4e'),
 'scidocs_qrels':('BeIR/scidocs-qrels','735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc'),
 'doris':('mteb/BIRCO-DorisMae-Test','71bd4abb260b3c0e38c51354179e41c16192522a')}
files={}
for name,(repo,rev) in src.items():
 meta=requests.get('https://huggingface.co/api/datasets/'+repo+'/revision/'+rev,timeout=18).json()
 assert meta['sha']==rev
 for a in meta['siblings']:
  f=a['rfilename']
  if not f.endswith(('.parquet','test.tsv')):continue
  url='https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+f
  r=requests.get(url,timeout=90)
  r.raise_for_status()
  sha=hashlib.sha256(r.content).hexdigest()
  task=name.split('_')[0]
  kind='qrels' if f.startswith('data/default') or f=='test.tsv' else 'corpus' if 'corpus' in f else 'queries'
  if f.endswith('.parquet'):
   s=pq.ParquetFile(pa.BufferReader(r.content))
   print(name,f,len(r.content),s.schema.names,s.metadata.num_rows)
   if kind=='qrels':
    from collections import Counter
    for field in s.schema.names:
     if 'score' in field or 'relev' in field:
      x=s.read(columns=[field],use_threads=False).to_pydict()[field]
      print(field,Counter(x).most_common(15))
  else:print(name,f,len(r.content),r.content.splitlines()[0])
  files.setdefault(task,{})[kind]=dict(url=url,sha=sha,name=f.split('/')[-1] if task=='scidocs' else kind+'.parquet')
  Path('external_input.json').write_text(json.dumps(files,indent=2))
  time.sleep(1.)
