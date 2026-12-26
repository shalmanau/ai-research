"""Frozen STS evaluation of all final-branch interventions, sharing the E5 trunk."""
from pathlib import Path
import numpy as np
from itertools import islice
from similarity_inputs import read as dataset,NAMES
from channel_perturb import BASE,EDIT,OUT as MAP,setup,outputs,load_weights,Tokenizer,HASH,digest,ROOT,branches,read
from channel_compact import STORE,EXTRA
import json,time,hashlib
import compact_restore as restore
OUT=Path('results/compact_similarity');OUT.mkdir(parents=True,exist_ok=True)
def load(file):
 with np.load(file) as z:return dict(z)
def changes(a,R,F,length,inv):
 yield from islice(outputs(a,R,F,length,inv),len(BASE))
 for name in EXTRA:
  obj=load(STORE/(name+'.npz'));L=obj['L'];H=obj['H'];offset=obj['offset']
  Y=R+(R@L)@H.T+offset
  x=read(Y,length,a)['mean'][inv].astype('f')
  if name=='project':assert np.max(abs(x@obj['kernel']))<1.e-6
  yield name,x
def embed(terms):
 start=time.process_time()
 cache=np.empty((len(terms),len(EDIT),384),dtype='f')
 added=np.empty((len(terms),len(restore.EXTRA),384),dtype='f')
 model=load_weights();a=setup();g=restore.prepare(a);del a['residual']
 assert digest(ROOT/'tokenizer.json')==HASH['tokenizer.json']
 tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_padding();tok.no_truncation()
 total=0;longest=0
 for i in range(0,len(terms),512):
  chunk=terms[i:i+512]
  order,length,R,F=branches(model,tok,chunk)
  total+=int(length.sum());longest=max(longest,int(length.max()))
  assert longest<=512
  for j,(name,x) in enumerate(changes(a,R,F,length,np.argsort(order))):
   assert name==EDIT[j] and np.allclose((x*x).sum(1),1.,atol=2.e-6)
   cache[i:i+len(chunk),j]=x
  assert j+1==len(EDIT)
  for j,(name,x) in enumerate(restore.vectors(a,g,R,F,length,np.argsort(order),restore.EXTRA)):
   assert name==restore.EXTRA[j]
   added[i:i+len(chunk),j]=x
  assert j+1==len(restore.EXTRA)
  del R,F
  print('Encoded',i+len(chunk),'of',len(terms),'tokens',total,'CPU',round(time.process_time()-start,1),flush=True)
 return cache,total,longest,added
def score(keys,X):
 left=X[keys[0]];right=X[keys[1]]
 def cosine(x,y):return np.einsum('ij,ij->i',x.astype('d'),y.astype('d'))
 out={}
 for i,name in enumerate(EDIT):
  A=left[:,i];B=right[:,i];a=left[:,0]
  out[name+'_direct']=cosine(A,B)
  out[name+'_mixed']=cosine(a,B)
  for block in range(4):
   z=load(MAP/f'map_{name}_{block}.npz')
   for m in ['moment3','joint']:
    q=z['permutation'][z['map_'+m]]
    assert np.array_equal(np.sort(q),np.arange(384))
    out[f'{name}_{m}_{block}']=cosine(a,B[:,q].copy())
 assert len(out)==160
 return out
def run():
 files=dataset()
 terms=list(dict.fromkeys(r[f'sentence{i}'] for k in NAMES for r in files[k] for i in (1,2)))
 index={s:i for i,s in enumerate(terms)}
 if all((OUT/(k+'.npz')).exists() and (restore.DEST/('sts_'+k+'.npz')).exists() for k in NAMES):
  print('All scores already present');return
 print('Unique sentences',len(terms),'pairs',sum(map(len,files.values())),flush=True)
 X,tokens,longest,added=embed(terms)
 data=dict(sentences=len(terms),pairs=sum(map(len,files.values())),tokens=tokens,longest=longest,
           edits=EDIT,sha=hashlib.sha256(json.dumps(terms).encode()).hexdigest())
 (OUT/'inputs.json').write_text(json.dumps(data,indent=2)+'\n')
 for k in NAMES:
  path=OUT/(k+'.npz')
  idx=np.array([[index[r[f'sentence{i}']] for r in files[k]] for i in (1,2)])
  out=score(idx,X)
  restore.save_extra_sts(k,idx,X,added)
  if path.exists():
   old=load(path)
   assert all(np.array_equal(v,old[m]) for m,v in out.items())
  else:
   temp=OUT/(k+'.tmp.npz')
   np.savez_compressed(temp,**out)
   temp.replace(path)
  print(k,'pairs',idx.shape[1],'variants',len(out),flush=True)
if __name__=='__main__':run()
