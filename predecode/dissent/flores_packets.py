"""Generate anonymous multilingual-e5-small F16 channel packets from FLORES-200."""
from kaggle_e5 import E5,HASH,Tokenizer,t,Path,digest
from pathlib import PurePosixPath
import numpy as np
import sys,time,json,tarfile,hashlib
URL='https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz'
SHA='b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6'
LANGS='afr_Latn amh_Ethi ben_Beng bul_Cyrl ces_Latn fin_Latn kat_Geor khm_Khmr mar_Deva swh_Latn urd_Arab yor_Latn'.split()
SPLITS=('dev','devtest')
MODEL_PATH=Path('../cache/multilingual-e5-small')
ARCHIVE=Path('data/flores200_dataset.tar.gz')
OUT=Path('results/channel_flores_packets')
def rows(file):
 assert digest(file)==SHA
 all_data={}
 with tarfile.open(file,'r|gz') as f:
  for item in f:
   path=PurePosixPath(item.name)
   if not item.isfile() or path.suffix[1:] not in SPLITS or path.stem not in LANGS:continue
   name=path.stem;s=path.suffix[1:]
   assert path.parts==('flores200_dataset',s,name+'.'+s)
   raw=f.extractfile(item).read()
   lines=[v.decode('utf-8').strip() for v in raw.split(b'\n')]
   if not lines[-1]:lines.pop()
   assert (name,s) not in all_data and len(lines)>=512 and all(lines)
   all_data[name,s]=lines
 assert len(all_data)==2*len(LANGS)
 return all_data
def choose(text,j,h):
 key=417591+113*j+1000000*h
 idx=np.random.default_rng(key).permutation(len(text))[:512]
 return idx,[text[i] for i in idx]
@t.inference_mode()
def encode_model(model,text):
 seqs=[a.ids for a in model.tok.encode_batch(['query: '+line for line in text])]
 stop=model.tok.token_to_id('</s>');pad=model.tok.token_to_id('<pad>');unk=model.tok.token_to_id('<unk>')
 assert all(a[-1]==stop and len(a)>1 for a in seqs)
 truncated=sum(len(a)>512 for a in seqs)
 seqs=[a if len(a)<=512 else a[:511]+[a[-1]] for a in seqs]
 lens=np.array([len(a) for a in seqs])
 order=np.argsort(lens,kind='stable')
 values=[]
 for i in range(0,len(order),32):
  idx=order[i:i+32];counts=lens[idx]
  ids=np.full((len(idx),int(max(counts))),pad,dtype='int64')
  for l,k in enumerate(idx):ids[l,:counts[l]]=seqs[k]
  mask=np.arange(ids.shape[1])[None,:]<counts[:,None]
  values.append(model.forward(t.from_numpy(ids),t.from_numpy(mask)).cpu().numpy())
 Y=np.concatenate(values)[np.argsort(order)]
 assert Y.shape==(512,384) and np.isfinite(Y).all() and np.allclose((Y*Y).sum(1),1.,atol=2.e-6)
 info=dict(truncated=int(truncated),tokens=int(lens.sum()),unknown=int(sum(a.count(unk) for a in seqs)),
           max_length=int(lens.max()),duplicates=len(text)-len(set(text)))
 return Y,info
def packet(Y,j,h):
 seed=722017+199*j+h
 p=np.random.default_rng(seed).permutation(384)
 X=Y[:,p].copy().astype('f')
 X-=X.mean(0)
 X/=np.linalg.norm(X,axis=0).clip(min=1e-6)
 K=X.T@X
 b=K[np.tril_indices(384)].astype('<f2').view('u1')
 assert b.size==147840 and np.isfinite(K).all()
 return b,p
def generate(model_path,archive,out,cores=1,names=LANGS):
 t.set_num_threads(cores);t.set_num_interop_threads(1)
 out.mkdir(parents=True,exist_ok=True)
 corpus=rows(archive);model=E5(model_path)
 for j,l in enumerate(LANGS):
  if l not in names:continue
  path=out/(l+'.npz')
  if path.exists():continue
  start=time.process_time()
  metadata=dict(archive=SHA,weights=HASH,language=l,torch=t.__version__,threads=cores)
  record={};vectors=[];spellings=[]
  for h,group in enumerate(SPLITS):
   strings=corpus[l,group];indices,text=choose(strings,j,h)
   y,info=encode_model(model,text);vectors.append(y);spellings.extend(text)
   metadata[group]=dict(pool=len(strings),**info)
   record['rows_'+group]=indices
   print(l,group,info,round(time.process_time()-start,1),flush=True)
  vectors.append(np.concatenate(vectors))
  metadata['duplicates']=len(spellings)-len(set(spellings))
  for h,(group,values) in enumerate(zip(SPLITS+('both',),vectors)):
   stream,p=packet(values,j,h)
   record['f16_'+group]=stream
   record['permutation_'+group]=p.astype('int16')
   record['sha_'+group]=hashlib.sha256(stream.tobytes()).hexdigest()
  np.savez_compressed(path,meta=json.dumps(metadata),**record)
  print('saved',path,round(time.process_time()-start,1),flush=True)
if __name__=='__main__':generate(MODEL_PATH,ARCHIVE,OUT,names=sys.argv[1:] or LANGS)
