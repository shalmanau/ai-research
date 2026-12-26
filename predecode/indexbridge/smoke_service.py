"""Start the CLI in a clean tree with only public documents and an exported factor."""
from pathlib import Path
import tempfile,os,subprocess,sys,json,shutil
import numpy as np
from get_stemmer import dest
from reserve import split
def execute():
 root=Path.cwd()
 task='nfcorpus'
 _,questions,_,_,fields=split(task)
 with np.load('reserve/nfcorpus_compress.npz',allow_pickle=False) as data:
  first=list(data['names']).index('mini_principal_4')
  expected=data['tops'][first,0]
 from dataset import read_text
 papers=read_text(Path('corpus/nfcorpus_corpus.parquet'))
 ordered=list(papers)
 with tempfile.TemporaryDirectory(dir=root) as work:
  place=Path(work)
  for file in ('retired_search.py','compression.py','zero.py','bridge.py','get_stemmer.py','dataset.py'):
   shutil.copyfile(root/file,place/file)
  (place/'corpus').mkdir();(place/'.deps').mkdir()
  os.link(root/'corpus/nfcorpus_corpus.parquet',place/'corpus/nfcorpus_corpus.parquet')
  os.link(root/dest,place/dest)
  def invoke(*args):
   out=subprocess.run([sys.executable,'retired_search.py',*args],check=True,capture_output=True,cwd=place)
   return json.loads(out.stdout)
  payload=invoke('export',task,'idx.ridx','--old','mini','--mode','principal4','--archive',str((root/'../data/index256').resolve()))
  assert payload['bytes']==3633*64+256+39
  assert not (place/'cache').exists() and not (place/'data').exists()
  response=invoke('search',task,'idx.ridx','--query',questions[0])
  top=[r['doc_id'] for r in response['top']]
  assert top==[ordered[i] for i in expected]
  ordinary=invoke('search',task,'idx.ridx','--query','fruit and vegetables','--k','5')
  assert len(ordinary['top'])==5
  nohit=invoke('search',task,'idx.ridx','--query','zzzznonexistenttermqxqm398')
  assert not nohit['matched_vocabulary'] and nohit['top']==[]
  print('CLI verified without model files',payload,'10 exact positions and separate arbitrary/OOV query checks')
if __name__=='__main__':execute()
