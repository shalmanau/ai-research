"""Public corpus CLI smoke test in a clean tree without any vector archives or encoders."""
from pathlib import Path
import tempfile,subprocess,sys,shutil,json,hashlib,os
import numpy as np
from get_stemmer import dest
from reserve import split
from tables import read

def run():
 root=Path.cwd()
 task='nfcorpus'
 data,questions,gold,meta,fields=split(task)
 path=Path('append/nfcorpus_random_mini.npz')
 info=read(path.with_suffix('.csv'))[0]
 with np.load(path,allow_pickle=False) as z:
  new=z['new'][0];rank=z['top10'][0,:len(questions)]
 doc=data['doc_ids']
 ix=next(i for i,row in enumerate(rank) if row[0]>=0 and new[row[0]] and doc[row[0]] in gold[i])
 def invoke(folder,*args):
  completed=subprocess.run([sys.executable,*args],cwd=folder,check=True,stdout=subprocess.PIPE,text=True)
  return json.loads(completed.stdout)
 with tempfile.TemporaryDirectory(dir=root) as work:
  place=Path(work)
  for src in ('retired_search.py','retired_append.py','compression.py','zero.py','bridge.py','get_stemmer.py','dataset.py'):
   shutil.copyfile(root/src,place/src)
  (place/'corpus').mkdir();(place/'.deps').mkdir()
  os.link(root/'corpus/nfcorpus_corpus.parquet',place/'corpus/nfcorpus_corpus.parquet')
  os.link(root/dest,place/dest)
  index=place/'old.ridx';ids=place/'ids.json';out=place/'grown.ridx'
  before=invoke(root,'retired_append.py','freeze',task,str(ids),str(index),'--old','mini')
  assert hashlib.sha256(index.read_bytes()).hexdigest()==info['old_digest']
  assert not list(place.rglob('*.npz')) and not list(place.rglob('*.safetensors'))
  after=invoke(place,'retired_append.py','grow',task,ids.name,index.name,out.name)
  assert hashlib.sha256(out.read_bytes()).hexdigest()==info['final_digest']
  assert after['appended_bytes']==64*sum(new)
  response=invoke(place,'retired_search.py','search',task,out.name,'--query',questions[ix])
  assert [r['doc_id'] for r in response['top']]==[doc[j] for j in rank[ix]]
  print('Verified archived and grown files byte-for-byte, ranked all ten positions, first article previously missing.')
  result=dict(before=before,after=after,query_row=ix,first_is_new=True,checked=10,
              old_sha=info['old_digest'],grown_sha=info['final_digest'])
  (root/'append/smoke.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
