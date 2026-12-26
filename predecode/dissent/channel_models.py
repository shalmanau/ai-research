"""Frozen encoders and decoders, same weak-prior solver without model tuning."""
from pathlib import Path
import numpy as np
from weak_core import weak_maps,diagnostics
from channel_audit import raw,canon,dump
from safetensors import safe_open
import covariance as c
import json,sys,time,hashlib
BASE=Path('../cache')
OUT=Path('results/channel_models')
OUT.mkdir(exist_ok=True,parents=True)
ENC={'en':'all-MiniLM-L6-v2','ru':'rubert-tiny2','zh-CN':'bge-small-zh-v1.5'}
DEC={'q05':('Qwen2.5-0.5B-Instruct',12),'sm':('SmolLM2-360M-Instruct',16)}
def encoder_params(name):
 root=BASE/name
 level=json.loads((root/'config.json').read_text())['num_hidden_layers']-1
 with safe_open(str(root/'model.safetensors'),framework='numpy') as f:
  suffix='encoder.layer.'+str(level)+'.output.LayerNorm.weight'
  keys=[x for x in f.keys() if x.endswith(suffix)]
  assert len(keys)==1
  gamma=f.get_tensor(keys[0]).astype('d')
  beta=f.get_tensor(keys[0][:-len('weight')]+'bias').astype('d')
 assert np.isfinite(gamma).all() and (abs(gamma)>0).all()
 return gamma,beta
def encoders(l):
 name=ENC[l]
 ids=[];vec=[];spells=[]
 for split,count in [('test',1536),('validation',512)]:
  with np.load(BASE/f'embed_{l}_{l}_massive_{split}.npz') as u:
   q=u['ids'].astype('int64');v=u['vec']
  tables=[raw('massive',language,split) for language in [l,'en']]
  assert len(q)==len(v)==count and set(q)<=set(tables[0])
  for a in tables:
   assert np.array_equal(q,np.asarray(list(a))[np.random.default_rng(8329).permutation(len(a))[:count]])
  ids.extend(q);vec.append(v)
  spells.extend([(canon(a[i]['text']),canon(b[i]['text'])) for i in q for a,b in [tables]])
 ids=np.asarray(ids)
 assert len(set(ids))==2048
 x=np.concatenate(vec)
 assert x.shape[:2]==(2048,2) and np.allclose((x*x).sum(2),1,atol=2e-6)
 si=np.arange(1024)
 seen=[{spells[i][k] for i in si} for k in range(2)]
 eligible=np.array([i for i in range(1024,2048) if all(spells[i][k] not in seen[k] for k in range(2))])
 assert len(eligible)>512
 ref=encoder_params(name)
 for cohort,ix in enumerate([eligible[:512],eligible]):
  assert not set(ids[si])&set(ids[ix])
  meta=dict(repeated_records=1024-len(eligible))
  for col,label in [(1,'mean'),(0,'CLS')]:
   seed=193811+71*list(ENC).index(l)+cohort
   yield name,l,'512' if cohort==0 else 'all',label,seed,x[si,col],x[ix,col],ids[si],ids[ix],meta,ref
def token_blocks(tag,lang):
 import pyarrow.parquet as pq
 from tokenizers import Tokenizer
 name=DEC[tag][0]
 tokenizer=Tokenizer.from_file(str(BASE/name/'tokenizer.json'))
 filename,col={'wiki':('w2-train','text'),'news':('w2-news','text'),'sber':('sber','context')}[lang]
 path=BASE/(filename+'.parquet');done=set();ids=[];records=[]
 for batch in pq.ParquetFile(path).iter_batches(batch_size=512,columns=[col],use_threads=False):
  for rawtext in batch[0].to_pylist():
   if not rawtext.strip() or col=='context' and rawtext in done:continue
   done.add(rawtext)
   block=tokenizer.encode(rawtext.strip()+'\n',add_special_tokens=False).ids
   ids.extend(block)
   records.extend([canon(rawtext)]*len(block))
   if len(ids)>=48*128:break
  if len(ids)>=48*128:break
 tok=np.array(ids[:48*128],dtype='int64').reshape(48,128)
 spans=[set(records[k*128:(k+1)*128]) for k in range(48)]
 h=np.load(BASE/f'cortex/{tag}-{lang}-{DEC[tag][1]}-0.npy',mmap_mode='r')
 assert h.ndim==3 and h.shape[:2]==(48,128) and h.dtype==np.dtype('float16')
 return tok,spans,h[:,4:].copy()
def hashrow(y):
 return hashlib.sha256(y.tobytes()).digest()
def decoders(tag,lang):
 name,k=DEC[tag]
 a,sa,ha=token_blocks(tag,'wiki');b,sb,hb=token_blocks(tag,lang)
 src=set.union(*sa)
 shared=set.union(*sb)&src
 tok={hashrow(x) for x in a}
 hids={hashrow(y) for x in ha for y in x}
 lexical=np.array([bool(t&shared) for t in sb])
 block=np.array([hashrow(x) in tok for x in b])
 hidden=np.array([any(hashrow(y) in hids for y in x) for x in hb])
 eligible=np.flatnonzero(~(lexical|block|hidden))
 assert len(eligible)>10
 meta=dict(repeated_records=len(shared),target_blocks_with_shared_text=int(lexical.sum()),
           shared_token_blocks=int(block.sum()),target_blocks_with_shared_state=int(hidden.sum()),
           eligible_blocks=len(eligible),layer=k,source_sha=hashlib.sha256(a.tobytes()).hexdigest(),
           target_sha=hashlib.sha256(b.tobytes()).hexdigest())
 X=ha.reshape(-1,ha.shape[2]).astype('f')
 for cohort,ix in enumerate((eligible[:10],eligible)):
  Y=hb[ix].reshape(-1,hb.shape[2]).astype('f')
  assert not set.union(*(sb[i] for i in ix))&src
  seed=487901+93*list(DEC).index(tag)+17*int(lang=='news')+cohort
  yield name,lang,'10' if cohort==0 else 'all','residual',seed,X,Y,a,b[ix],meta,None
def correlation64(X):
 Y=X.astype("d");Y-=Y.mean(0)
 n=np.linalg.norm(Y,axis=0);assert np.all(n>0)
 Y/=n
 K=(Y.T@Y).astype("f")
 assert np.allclose(np.diag(K),1.,atol=1.e-6)
 return K
def one(name,lang,subset,readout,seed,X,Y,source,target,meta,ln):
 path=OUT/f'{name}_{lang}_{subset}_{readout}.npz'
 if path.exists():return
 start=time.process_time()
 d=X.shape[1];p=np.random.default_rng(seed).permutation(d)
 U=Y[:,p].copy()
 K=correlation64(X);H=correlation64(U)
 maps,aux=weak_maps(K,H)
 # Actual coordinate order enters only after all assignments are complete.
 info=dict(model=name,target=lang,subset=subset,readout=readout,source_n=len(X),target_n=len(Y),channels=d,seed=seed,**meta,**diagnostics(aux,p))
 if ln is not None:
  g,b=ln
  info.update(LN_constant=float(np.sum(b/g)),min_gain=float(min(abs(g))),negative_gains=int(sum(g<0)))
  for key,Z,columns,measurements in [('source',X,np.arange(d),aux[0]),('target',U,p,aux[1])]:
   sv=Z.astype('d').std(0)/g[columns]
   q=measurements[2]
   info[key+'_LN_cos']=float(abs(sv@q)/np.linalg.norm(sv))
   info[key+'_projection_sd']=float(np.std(Z@(1./g[columns])))
 data=dict(source_ids=source,target_ids=target,permutation=p,metadata=json.dumps(info))
 hits={}
 for m,pi in maps.items():
  assert np.array_equal(np.sort(pi),np.arange(d))
  hits[m]=int(sum(p[pi]==np.arange(d)))
  if hits[m]==d:assert np.array_equal(U[:,pi],Y)
  data['map_'+m]=pi.astype('int16')
 np.savez_compressed(path,**data)
 print(name,lang,subset,readout,d,len(X),len(Y),round(time.process_time()-start,1),round(info['corr_weak2'],4),round(info.get('target_LN_cos',-1),4),hits,flush=True)
def aggregate():
 rows=[]
 for path in sorted(OUT.glob('*.npz')):
  with np.load(path) as a:z=dict(a)
  meta=json.loads(str(z['metadata']))
  p=z['permutation'];d=meta['channels']
  assert np.array_equal(p,np.random.default_rng(meta['seed']).permutation(d))
  if meta['readout']=='residual':assert not set(map(tuple,z['source_ids']))&set(map(tuple,z['target_ids']))
  else:assert not set(z['source_ids'])&set(z['target_ids'])
  for m in ['mid','null','second','weak2']:
   pi=z['map_'+m];assert np.array_equal(np.sort(pi),np.arange(d))
   hits=int(sum(p[pi]==np.arange(d)))
   rows.append(dict(**meta,method=m,hits=hits,accuracy=hits/d))
 dump('channel_models',rows)
if __name__=='__main__':
 flags=sys.argv[1:] or ['encoder','decoder']
 if 'encoder' in flags:
  for code in ENC:
   for item in encoders(code):one(*item)
 if 'decoder' in flags:
  for tag,language in [('q05','sber'),('sm','sber'),('sm','news')]:
   for item in decoders(tag,language):one(*item)
 aggregate()
