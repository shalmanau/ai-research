import os,time
start=time.process_time()
import torch as t
t.set_num_threads(1);t.set_num_interop_threads(1)
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from safetensors.torch import load_file
from tokenizers import Tokenizer
import json
base=Path('../cache')
models={'mini':'all-MiniLM-L6-v2','e5':'multilingual-e5-small'}
class LM:
 def __init__(self,key):
  self.key=key
  root=base/models[key];self.tok=Tokenizer.from_file(str(root/'tokenizer.json'))
  self.tok.no_padding();self.tok.no_truncation()
  self.c=json.loads((root/'config.json').read_text())
  self.w=load_file(str(root/'model.safetensors'))
  assert self.c['hidden_size']==384 and self.c['num_attention_heads']==12 and self.c['hidden_act']=='gelu'
 def forward(self,ids,mask):
  w=self.w;B,L=ids.shape
  def norm(x,k):
   return F.layer_norm(x,(384,),w[k+'.weight'],w[k+'.bias'],self.c['layer_norm_eps'])
  def linear(x,k):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
  x=w['embeddings.word_embeddings.weight'][ids]+w['embeddings.token_type_embeddings.weight'][0]+w['embeddings.position_embeddings.weight'][:L]
  x=norm(x,'embeddings.LayerNorm')
  for j in range(self.c['num_hidden_layers']):
   k='encoder.layer.'+str(j)+'.'
   def attention(part):
    return linear(x,k+'attention.self.'+part).reshape(B,L,12,32).transpose(1,2)
   out=F.scaled_dot_product_attention(attention('query'),attention('key'),attention('value'),attn_mask=mask[:,None,None,:])
   x=norm(x+linear(out.transpose(1,2).reshape(B,L,384),k+'attention.output.dense'),k+'attention.output.LayerNorm')
   x=norm(x+linear(F.gelu(linear(x,k+'intermediate.dense')),k+'output.dense'),k+'output.LayerNorm')
  m=mask[:,:,None].float()
  return F.normalize((x*m).sum(1)/m.sum(1),dim=1)
if __name__=='__main__':
 print('import',time.process_time()-start)
 with t.inference_mode():
  for key in models:
   m=LM(key)
   b=16
   for length in (32,128,192):
    t0=time.process_time()
    z=m.forward(t.zeros((b,length),dtype=t.long),t.ones((b,length),dtype=t.bool))
    elapsed=time.process_time()-t0
    print(key,length,b,'tokens/CPU sec',int(b*length/elapsed),'total sec',round(time.process_time()-start,1))
