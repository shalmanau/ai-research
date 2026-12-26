"""Check an actual stock BERT replacement on 32 held-out E5 requests, then time it."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
 os.environ[key]='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
import torch.nn.functional as F
import transformers
from transformers import BertModel
import json,time,platform
from kaggle_e5 import HASH,digest,Tokenizer,examples
from compact_e5 import replace_last_ffn
ROOT=Path('../cache/multilingual-e5-small')
OUT=Path('results/channel_compact')
class Skip(nn.Module):
 def __init__(self,norm):super().__init__();self.LayerNorm=norm
 def forward(self,hidden_states,input_tensor):return self.LayerNorm(input_tensor)
def load():
 for name,h in HASH.items():assert digest(ROOT/name)==h
 model=BertModel.from_pretrained(ROOT,local_files_only=True,attn_implementation='sdpa',add_pooling_layer=False).eval()
 tok=Tokenizer.from_file(str(ROOT/'tokenizer.json'));tok.no_truncation();tok.no_padding()
 _,ids,text,_=next(examples('en','validation',Path('data')))
 with np.load('../data/e5/massive_e5.npz') as z:
  assert np.array_equal(ids,z['en_validation_ids'])
  reference=z['en_validation'][:32]
 seq=[o.ids for o in tok.encode_batch(['query: '+s for s in text[:32]])]
 def batch(n):
  lengths=np.asarray([len(s) for s in seq[:n]])
  x=np.full((n,int(lengths.max())),tok.token_to_id('<pad>'),dtype=np.int64)
  for i,q in enumerate(seq[:n]):x[i,:len(q)]=q
  m=np.arange(x.shape[1])[None,:]<lengths[:,None]
  return t.from_numpy(x),t.from_numpy(m.astype('int64'))
 return model,ids[:32],reference,{n:batch(n) for n in (1,32)}
def pool(x,m):
 q=m[:,:,None].to(x.dtype)
 return F.normalize((x*q).sum(1)/q.sum(1),dim=1)
@t.inference_mode()
def run():
 t.set_num_threads(1);t.set_num_interop_threads(1)
 model,ids,reference,batches=load()
 def output(n):
  x,m=batches[n]
  return pool(model(input_ids=x,attention_mask=m).last_hidden_state,m)
 layer=model.encoder.layer[-1]
 modes={'full':(layer.intermediate,layer.output)}
 capture=[]
 handle=layer.intermediate.register_forward_pre_hook(lambda module,args:capture.append(args[0].detach()))
 orig=output(32);handle.remove();assert len(capture)==1
 delta=float(np.max(abs(orig.numpy()-reference)))
 assert delta<5.e-5,delta
 replace_last_ffn(model)
 modes.update(project=(layer.intermediate,layer.output),skip=(nn.Identity(),Skip(layer.output.LayerNorm).eval()))
 V=layer.output.plane.detach().cpu().double().numpy()
 with np.load(OUT/'project.npz') as z:
  L=z['L'];kernel=z['kernel']
 p_gap=float(abs(V@V.T-L@L.T).max());assert p_gap<1.e-6
 R=capture[0]
 reference_y=layer.output.LayerNorm(R@(t.eye(384)-t.tensor(L@L.T,dtype=t.float32)))
 expected=pool(reference_y,batches[32][1])
 def forbidden(module,inputs):raise RuntimeError('Projected output touched the original FFN')
 handles=[a.dense.register_forward_pre_hook(forbidden) for a in modes['full']]
 y=output(32)
 for hook in handles:hook.remove()
 proj_max=float((y-expected).abs().max())
 kernel_max=float(abs(y.numpy()@kernel).max())
 assert proj_max<5.e-5 and kernel_max<1.e-5
 meta=dict(torch=t.__version__,transformers=transformers.__version__,model_sha=HASH['model.safetensors'],threads=t.get_num_threads(),architecture=platform.machine(),
           original_max=delta,projector_max=p_gap,project_max=proj_max,kernel_max=kernel_max,ids=ids.tolist(),cosine=float((orig*y).sum(1).mean()),parameters={})
 def active(name):
  layer.intermediate,layer.output=modes[name]
 for name in modes:
  active(name)
  p=sum(q.numel() for q in model.parameters())
  h=sum(q.numel() for q in layer.output.buffers())
  meta['parameters'][name]=dict(parameters=p,extra=h,total=p+h)
 assert meta['parameters']['full']['total']-meta['parameters']['project']['total']==1181568-768
 print('Implementation validated',meta,flush=True)
 timer=np.random.default_rng(93717)
 times=[];summary=[]
 for n in (1,32):
  for name in modes:
   active(name)
   for _ in range(2):output(n)
  group=[]
  for step in range(15):
   one={}
   for name in timer.permutation(list(modes)).tolist():
    active(name)
    a=time.perf_counter();b=time.process_time()
    q=output(n)
    cpu=time.process_time()-b;wall=time.perf_counter()-a
    assert t.isfinite(q).all()
    item=dict(n=n,length=int(batches[n][0].shape[1]),step=step,position=len(one),name=name,cpu=cpu,wall=wall)
    one[name]=item;times.append(item)
   group.append(one)
  for name in modes:
   med=dict(n=n,name=name,length=int(batches[n][0].shape[1]))
   for metric in ('cpu','wall'):
    scores=[r[name][metric] for r in group]
    ratios=[r[name][metric]/r['full'][metric] for r in group]
    med[metric]=float(np.median(scores));med[metric+'_ratio']=float(np.median(ratios))
    med[metric+'_low'],med[metric+'_high']=np.quantile(ratios,[.25,.75]).tolist()
   summary.append(med);print(med,flush=True)
 assert len(times)==90 and len(summary)==6
 (OUT/'timing.json').write_text(json.dumps(dict(metadata=meta,runs=times,summary=summary),indent=2)+'\n')
if __name__=='__main__':run()
