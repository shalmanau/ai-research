"""One fixed pooling, prefix and tokenization policy for both local and hosted runs."""
from pathlib import Path
import numpy as np
import time,os,json,hashlib,gc
from download import fetch,get_corpus,DS
from dataset import fetch_data,digest_ids
from speed import LM,start,models,t
WEIGHTS={
 'mini':('sentence-transformers/all-MiniLM-L6-v2','1110a243fdf4706b3f48f1d95db1a4f5529b4d41',(
  'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037',
  '953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41',
  '53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db')),
 'e5':('intfloat/multilingual-e5-small','614241f622f53c4eeff9890bdc4f31cfecc418b3',(
  '0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39',
  '69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959',
  '1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'))}
def models_or_fail(root,key,allow):
 name,rev,hs=WEIGHTS[key]
 for path,sha in zip(('tokenizer.json','config.json','model.safetensors'),hs):
  p=root/models[key]/path
  if not p.exists() and not allow:raise FileNotFoundError(p)
  fetch('https://huggingface.co/'+name+'/resolve/'+rev+'/'+path,p,sha)
@t.inference_mode()
def encode(lm,d,max_len,budget=None,checkpoint=None):
 first=time.process_time();key=lm.key;n=len(d['docs'])
 seqs=[('passage: ' if key=='e5' else '')+s for s in d['docs']]+[('query: ' if key=='e5' else '')+s for s in d['queries']]
 tokens=[a.ids for a in lm.tok.encode_batch(seqs,add_special_tokens=True)]
 sep=lm.tok.token_to_id('</s>' if key=='e5' else '[SEP]');cls=lm.tok.token_to_id('<s>' if key=='e5' else '[CLS]')
 assert all(a[0]==cls and a[-1]==sep for a in tokens)
 lengths=np.array(list(map(len,tokens)),dtype=np.int32)
 lens=np.minimum(lengths,max_len)
 tokens=[a[:max_len-1]+[sep] if len(a)>max_len else a for a in tokens]
 order=np.argsort(lens,kind='stable')
 print('rows',len(tokens),'sum token counts',int(lens.sum()),'truncated',int(sum(lengths>max_len)),flush=True)
 total=len(tokens)
 if checkpoint and checkpoint.exists():
  with np.load(checkpoint,allow_pickle=False) as cp:
   assert np.array_equal(cp['order'],order)
   assert cp['key']==key and cp['max_len']==max_len
   out=cp['out'];offset=int(cp['offset'])
 else:
  out=np.zeros((total,384),dtype='f');offset=0
 step=32 if max_len<=128 else 16
 for j in range(offset,total,step):
  i=order[j:j+step];m=lens[i].max()
  x=np.full((len(i),m),lm.c['pad_token_id'],dtype='int64')
  for row,k in enumerate(i):x[row,:lens[k]]=tokens[k]
  mask=np.arange(m)[None,:]<lens[i,None]
  out[i]=lm.forward(t.from_numpy(x),t.from_numpy(mask)).numpy()
  complete=j+len(i)
  if j==offset or complete%256==0 or complete==total:
   print('encoded',complete,'/',total,'model CPU',round(time.process_time()-first,2),'cumulative CPU',round(time.process_time()-start,2),flush=True)
  if complete<total and budget and time.process_time()-start>budget:
   np.savez(checkpoint,key=key,order=order,out=out,offset=complete,max_len=max_len)
   raise TimeoutError('CPU budget for the local encoder spent')
 assert np.isfinite(out).all() and np.max(abs(np.linalg.norm(out,axis=1)-1))<2.e-5
 return dict(docs=out[:n],queries=out[n:],lengths=lengths,used=lens)
def encode_suite(source,weights,out,max_len,hashes,allow=False,budget=None):
 out.mkdir(parents=True,exist_ok=True)
 for task in DS:
  checks=get_corpus(source,task,hashes)
  d=fetch_data(source,task)
  print(task,d['audit'],flush=True)
  for key in ('mini','e5'):
   p=out/f'{task}_{key}_{max_len}.npz'
   if p.exists():continue
   models_or_fail(weights,key,allow)
   first=time.process_time()
   lm=LM(key)
   q=encode(lm,d,max_len,budget,p.with_suffix('.partial.npz'))
   meta=dict(key=key,dataset=task,max_len=max_len,doc_hash=digest_ids(d['doc_ids']),query_hash=digest_ids(d['query_ids']),
             input_sha=checks,model=WEIGHTS[key],torch=str(t.__version__),numpy=str(np.__version__),threads=t.get_num_threads(),
             elapsed=time.process_time()-first,audit=d['audit'])
   tmp=p.with_suffix('.staging.npz')
   np.savez(tmp,**q,meta=json.dumps(meta))
   tmp.replace(p)
   print('done',task,key,'seconds',round(meta['elapsed'],2),'bytes',p.stat().st_size,flush=True)
   del lm,q
   gc.collect()
if __name__=='__main__':
 encode_suite(Path('corpus'),Path('../cache'),Path('local'),64,json.loads(Path('corpus/hashes.json').read_text()),False,3300)
