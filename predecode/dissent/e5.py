"""Shared pretrained encoder baseline. English labels only. No target domain hyperparameter tuning."""
import os
for k in 'OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS RAYON_NUM_THREADS'.split():os.environ[k]='1'
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
from official import *
from transformers import AutoModel,AutoTokenizer
import torch
import torch.nn.functional as F
import gc
torch.set_num_threads(1);torch.set_num_interop_threads(1)
root=Path('../cache/multilingual-e5-small')
out=Path('results/e5');out.mkdir(exist_ok=True,parents=True)
cache=Path('data/e5');cache.mkdir(exist_ok=True)
sha='1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477'
class Embedding:
 def __init__(self):
  with open(root/'model.safetensors','rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
  self.t=AutoTokenizer.from_pretrained(root,local_files_only=True)
  self.m=AutoModel.from_pretrained(root,local_files_only=True).float().eval()
 @torch.inference_mode()
 def encode(self,seqs):
  t0=time.perf_counter(); text=['query: '+s for s in seqs]
  order=np.argsort(np.asarray(list(map(len,text))),kind='stable')
  result=[];toks=0
  for i in range(0,len(order),64):
   q=self.t([text[j] for j in order[i:i+64]],max_length=512,truncation=True,padding=True,return_tensors='pt')
   h=self.m(**q).last_hidden_state
   m=q['attention_mask'].unsqueeze(-1).float();toks+=int(m.sum())
   result.append(F.normalize((h*m).sum(1)/m.sum(1),dim=1).numpy())
  z=np.concatenate(result)[np.argsort(order)]
  return z,dict(tokens=toks,seconds=time.perf_counter()-t0)
def vectors(m,l,split,ids=None):
 data=read('massive',l,split)
 if ids is not None:
  by_id={int(z['id']):z for z in data}; data=[by_id[int(i)] for i in ids]
 ids=np.array([int(z['id']) for z in data])
 f=cache/(l+'_'+split+'.npz')
 if f.exists():
  z=np.load(f); assert np.array_equal(ids,z['ids']) and z['sha'].item()==sha
  return z['vec'],ids,json.loads(z['info'].item())
 v,info=m.encode([z['text'] for z in data])
 np.savez(f,vec=v,ids=ids,sha=sha,info=json.dumps(info))
 print(l,split,v.shape,info,flush=True)
 return v,ids,info
def labels(split,ids,classes=None):
 ans=[];clss=[]
 for j,task in enumerate(('massive','intents')):
  d=label_rows('en',task,split)
  cs=sorted(set(d.values())) if classes is None else classes[j]; clss.append(cs)
  lookup={c:i for i,c in enumerate(cs)}
  ans.append(np.array([lookup[d[int(i)]] for i in ids]))
 return ans,clss
def kernel(X,k):
 if k==1:return X
 return (.5+.5*X)**k
def predict(z,method):
 k,w=method
 if k==0:return w[z.argmax(1)]
 return kernel(z,k)@w
def decisions(M):return [M[:,:18].argmax(1),M[:,18:].argmax(1)]
def run():
 m=Embedding()
 train=np.concatenate([trainpair('de',i,1.)[3] for i in range(3)])
 assert np.array_equal(train,np.load('results/official/de_1.0.npz')['english'])
 T,ids,mi=vectors(m,'en','train',train)
 V,j,vi=vectors(m,'en','validation')
 y,C=labels('train',ids);valy,_=labels('validation',j,C)
 y0=np.concatenate([np.eye(len(c),dtype='float32')[z] for c,z in zip(C,y)],axis=1)
 K=T@T.T;VD=V@T.T
 methods={}
 for k in (1,4,16):
  M=kernel(K,k)
  for lam in (.01,.1,.25,1.):
   q=solve(M+np.eye(len(T),dtype='float32')*lam,y0,assume_a='pos')
   methods[str(k)+'_'+str(lam)]=(k,q)
 methods['nn']=(0,y0)
 scores={}
 for name,param in methods.items():
  pred=decisions(predict(VD,param))
  scores[name]=[float((a==b).mean()) for a,b in zip(pred,valy)]
 best=max(scores,key=lambda a:sum(scores[a]))
 print('selection',best,scores,flush=True)
 (out/'selection.txt').write_text(json.dumps(dict(validation=scores,chosen=best,train=mi,val=vi,model_sha=sha,torch=torch.__version__),indent=2))
 for l in LANGS:
  X,ii,info=vectors(m,l,'test')
  z=np.load('results/official/'+l+'_1.0.npz');assert np.array_equal(ii,z['test'])
  fresh=~(z['dupe_en']|z['dupe_native']);D=X@T.T;rows=[];store=dict(test=ii)
  for meth,par in [('e5_fixed','1_0.25'),('e5_tuned',best)]:
   pred=decisions(predict(D,methods[par]))
   for task,classes,yhat in zip(('massive','intents'),C,pred):
    assert classes==list(z[task+'_classes'])
    target=z[task+'_truth'];ok=(yhat==target)
    rows.append(dict(language=l,method=meth,task=task,n=len(ii),score=float(ok.mean()),count=int(ok.sum()),fresh_n=int(fresh.sum()),fresh_score=float(ok[fresh].mean()),config=par,**info))
    store[task+'_'+meth]=yhat
  np.savez_compressed(out/(l+'.npz'),**store)
  (out/(l+'.json')).write_text(json.dumps(rows,indent=2))
  print(l,[(r['method'],r['task'],round(r['score'],4)) for r in rows],flush=True)
  gc.collect()
if __name__=='__main__':run()
