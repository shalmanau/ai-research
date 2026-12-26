import os,pathlib
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
import numpy as np,pyarrow.parquet as pq,sys,hashlib
from pathlib import Path
def books():
 path=Path('../../deeper/cache/book.parquet')
 if not path.exists():path=Path('cache/docs/book.parquet')
 if not path.exists():
  import requests
  path.parent.mkdir(parents=True,exist_ok=True)
  hf='https://huggingface.co/datasets/emozilla/pg19-test/resolve/c5e39bf32e33f9111323aa68d7d9000d22722035/data/test-00000-of-00001-29a571947c0b5ccc.parquet'
  with requests.get(hf,stream=True,timeout=90) as r:
   r.raise_for_status()
   with path.with_suffix('.part').open('wb') as out:
    for block in r.iter_content(2**20):out.write(block)
   path.with_suffix('.part').replace(path)
 with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 assert digest=='9aae5ddf035760257458cff08d2575d78a15f84eff867af7a87eff0681b01bfc'
 for i,b in enumerate(pq.ParquetFile(path).iter_batches(batch_size=1,columns=['text'])):
  x=b[0][0].as_py().encode()
  yield np.frombuffer(x,dtype='uint8')
def make(block=64):
 root=Path('cache')/f'pg{block}';root.mkdir(exist_ok=True,parents=True)
 seqs=[]
 for i,arr in enumerate(books()):
  # Discard short front matter and trailers when possible.
  if len(arr)>24576:arr=arr[8192:-4096]
  z=arr[:len(arr)//block*block].reshape(-1,block).copy()
  seqs.append(z)
 assert len(seqs)==100
 for tag,part in [('train',seqs[:75]),('dev',seqs[75:80]),('test',seqs[80:])]:
  rng=np.random.default_rng(30244)
  dat=[];doc=[]
  for i,s in enumerate(part):
   if tag!='train':
    idx=rng.choice(len(s),min(128,len(s)),replace=False)
    s=s[idx]
   dat.append(s);doc.append(np.full(len(s),i))
  z=np.concatenate(dat);d=np.concatenate(doc)
  if tag!='train':
   ix=np.argsort(np.concatenate([np.arange(len(s)) for s in dat]),kind='stable')
   z=z[ix];d=d[ix]
  np.save(root/(tag+'.npy'),z);np.save(root/(tag+'docs.npy'),d)
  print(tag,z.shape,'docs',len(part),'bytes',z.size,hashlib.sha256(z.tobytes()).hexdigest())
if __name__=='__main__':make(int(sys.argv[1]) if len(sys.argv)>1 else 64)
