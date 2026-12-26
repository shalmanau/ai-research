"""Fresh affine tests on four local Transformer checkpoints in four languages."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ.update(TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',HF_HUB_OFFLINE='1',HF_HOME='data/overlay_hf')
from pathlib import Path
import numpy as np
import gzip,hashlib,time,json,sys,unicodedata
from affine_update import normalize,f16,i8
from affine_adjust import encode,brackets
MODEL={'en':'all-MiniLM-L6-v2','ru':'rubert-tiny2','zh-CN':'bge-small-zh-v1.5','ko':'multilingual-e5-small'}
OUT=Path('results/affine_external');OUT.mkdir(parents=True,exist_ok=True)
CACHE=Path('../cache')
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canon(s):return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())
def dataset(l):
 path=Path(f'data/massive-{l}-test.json.gz')
 meta=json.loads(Path('../data/e5/massive_e5.json').read_text())
 expected=(json.loads(Path('results/extra_manifest.json').read_text())['hashes'][path.name]
           if l=='en' else meta['info'][l+'_test']['sha'])
 assert digest(path)==expected
 rows=[json.loads(line) for line in gzip.open(path,'rt')]
 p=np.random.default_rng(8329).permutation(len(rows))
 ids=np.array([int(rows[i]['id']) for i in p])
 assert len(set(ids))==len(ids)==2974
 text=[rows[i]['text'] for i in p]
 old=set(map(canon,text[:256]))
 return ids,text,np.asarray([canon(s) in old for s in text[256:]]),digest(path)
def real_model(l):
 import torch as t
 import torch.nn.functional as F
 import transformers
 from transformers import AutoModel,AutoTokenizer
 from tokenizers import Tokenizer
 start=time.process_time()
 root=CACHE/MODEL[l]
 hashes={n:digest(root/n) for n in ('config.json','model.safetensors','tokenizer.json')}
 expect=json.loads(Path('results/channel_odd_models_hashes.json').read_text())
 for n in ('config.json','model.safetensors'):assert hashes[n]==expect[str(root/n)]
 ids,text,duplicate,sha=dataset(l)
 model=AutoModel.from_pretrained(root,local_files_only=True,trust_remote_code=False).eval()
 last=model.encoder.layer[-1].output.LayerNorm
 g,b=last.weight.detach().numpy().astype('d'),last.bias.detach().numpy().astype('d')
 assert np.all(g!=0.)
 capture=[]
 handle=last.register_forward_pre_hook(lambda module,args:capture.append(args[0].detach()))
 if l=='ko':
  tk=Tokenizer.from_file(str(root/'tokenizer.json'))
  tk.no_padding();tk.no_truncation()
  def inputs(batch):
   rows=[z.ids for z in tk.encode_batch(['query: '+line for line in batch])]
   n=np.array(list(map(len,rows)));assert max(n)<=512
   q=np.full((len(batch),max(n)),tk.token_to_id('<pad>'),dtype='int64')
   for i,z in enumerate(rows):q[i,:len(z)]=z
   return {'input_ids':t.from_numpy(q),'attention_mask':t.from_numpy((np.arange(q.shape[1])[None,:]<n[:,None]).astype('int64'))}
 else:
  tk=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
  def inputs(batch):return tk(batch,padding=True,truncation=True,max_length=512,return_tensors='pt')
 order=np.argsort(list(map(len,text)));orig=[];target=[];raw=[];length=[]
 print(l,'loaded',len(g),'channels',flush=True)
 with t.inference_mode():
  for i in range(0,len(order),64):
   batch=inputs([text[j] for j in order[i:i+64]])
   states=model(**batch).last_hidden_state
   assert len(capture)==1
   hidden=capture.pop()
   mask=batch['attention_mask'].unsqueeze(-1).float()
   def pool(x):return (x*mask).sum(1)/mask.sum(1)
   old=pool(states);fresh=pool(F.layer_norm(hidden,(len(g),),eps=last.eps))
   verify=pool(F.layer_norm(hidden,(len(g),),last.weight,last.bias,last.eps))
   assert t.equal(verify,old)
   raw.append(old);orig.append(F.normalize(old,dim=1));target.append(F.normalize(fresh,dim=1))
   length.append(mask.sum(1)[:,0].to(t.long))
   if (i+64)%512==0:print(l,'encoded',i+64,round(time.process_time()-start,1),flush=True)
 handle.remove()
 unpack=lambda q:t.cat(q).numpy()[np.argsort(order)]
 X,Z,Y=unpack(orig),unpack(raw),unpack(target)
 if l!='ko':
  with np.load(CACHE/f'embed_{l}_{l}_massive_test.npz') as prev:
   assert np.array_equal(prev['ids'].astype('int64'),ids[:1536])
   delta=abs(X[:1536]-prev['vec'][:,1]).max()
 else:
  with np.load('../data/e5/massive_e5.npz') as prev:
   original=prev[l+'_test_ids'];idx=np.argsort(original)[np.searchsorted(np.sort(original),ids)]
   assert np.array_equal(original[idx],ids)
   delta=abs(X-prev[l+'_test'][idx]).max()
 assert delta<5.e-5,(l,delta)
 print(l,'official replay',float(delta),round(time.process_time()-start,1),flush=True)
 checks=dict(ids=ids,canonical=duplicate,length=unpack(length),source_sha=hashlib.sha256(X.tobytes()).hexdigest(),
             bank_sha=hashlib.sha256(Y[:256].tobytes()).hexdigest(),gain=g,bias=b,maximum_error=float(delta),dataset_sha=sha,
             source=json.dumps(dict(model=MODEL[l],torch=t.__version__,transformers=transformers.__version__,files=hashes)))
 return X.astype('d'),Z.astype('d'),Y.astype('d'),checks

def formats(x,w,r,g,b):
 yield 'fp32',x,4*len(g)
 for fmt in ['fp16','int8']:
  lo,hi,near,scale=brackets(x,fmt)
  size=2*len(g) if fmt=='fp16' else len(g)+4
  yield fmt,near,size
  if fmt=='fp16':
   h=f16(x,w)[0].astype('d')
   q=encode(x,g,b,fmt,r).astype('d')
  else:
   v,s,_=i8(x,w)
   z,other=encode(x,g,b,fmt,r)
   assert np.array_equal(scale,s) and np.array_equal(s,other)
   d=scale.astype('d')[:,None]
   h=v*d;q=z*d
  suffix='16' if fmt=='fp16' else '8'
  assert np.all((h==lo)|(h==hi)) and np.all((q==lo)|(q==hi))
  yield 'balanced'+suffix,h,size
  yield 'pair'+suffix,q,size
def one(l):
 path=OUT/(l+'.npz')
 if path.exists():return
 start=time.process_time()
 x,z,target,a=real_model(l)
 g=a['gain'];b=a['bias'];w=1./g;B=float(w@b);a['B']=B
 assert B!=0.
 bank=target[:256];t=target[256:];x=x[256:];r=np.linalg.norm(z[256:],axis=1)
 a['radius']=r;a['neighbors']=(t@bank.T).argmax(1).astype('int16')
 for name,y,size in formats(x,w,r,g,b):
  prefix=name+'_'
  h=y@w/B
  a[prefix+'bytes']=size;a[prefix+'h']=h;a[prefix+'input']=np.linalg.norm(y-x,axis=1)
  if name in ('fp16','int8'):nearest=y
  if name!='fp32':a[prefix+'changed']=(y!=nearest).sum(1).astype('int16')
  for tag,new in [('rewrite',normalize((y-h[:,None]*b)/g)),('oracle',normalize((y-b/r[:,None])/g)),('unchanged',normalize(y))]:
   a[prefix+tag+'_neighbor']=(new@bank.T).argmax(1).astype('int16')
   a[prefix+tag+'_error']=np.linalg.norm(new-t,axis=1)
  print(l,name,'computed',round(time.process_time()-start,1),flush=True)
 tmp=OUT/(l+'.partial.npz')
 np.savez_compressed(tmp,**a);tmp.replace(path)
def run():
 import torch
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for l in MODEL:
  if len(sys.argv)>1 and l not in sys.argv[1:]:continue
  one(l)
if __name__=='__main__':run()
