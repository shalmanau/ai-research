import os,re,sys,time,json,gzip,math
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from safetensors import safe_open
import torch as t
import torch.nn.functional as F
t.set_num_threads(1);t.set_num_interop_threads(1)
src=Path('../cache/Qwen2.5-0.5B-Instruct')
dst=Path('../cache/SmolLM2-360M-Instruct')
def tok(p): return Tokenizer.from_file(str(p/'tokenizer.json'))
def emb(p):
 with safe_open(str(p/'model.safetensors'),framework='pt',device='cpu') as f:
  return f.get_tensor('model.embed_tokens.weight')
class Align:
 def __init__(self):
  self.st,self.tt=tok(src),tok(dst)
  self.sv,self.tv=self.st.get_vocab(),self.tt.get_vocab()
  self.ss,self.ts=emb(src),emb(dst)
  self.shared=sorted(k for k in set(self.sv)&set(self.tv) if not k.startswith('<|'))
  self.a=[k for k in self.shared if re.fullmatch('Ġ[a-z]{2,}',k)]
  self.b=[self.sv[k] for k in self.a]
  self.z=[self.tv[k] for k in self.a]
  self.c=[self.sv[k] for k in self.sv if re.fullmatch('[一-鿿]+',self.st.decode([self.sv[k]]))]
  self.sc=t.tensor(self.c).sort().values
  self.mu=self.ss[self.sc].float().mean(0)
  self.sa=self.ss[self.b].float();self.ta=self.ts[self.z].float()
  self.smean=self.sa.mean(0);self.tmean=self.ta.mean(0)
  self.se=F.normalize(self.sa-self.smean)
  self.te=F.normalize(self.ta-self.tmean)
 def nearest(self):
  words=['中国','北京','首都','法国','猫','狗','天','明天','昨天','法律','支付','手机','车','火车','苹果','打开','关闭','音量','语音','商品','好','好用','不错','失望','很','满意','没有','不好','退货','质量','喜欢','讨厌','贵','酒店','空气','方向','缺点','经济','音乐','银行','电话','请','我','可以','优点','订单','送货']
  ids=[self.st.encode(x).ids for x in words]; c=[w[0] for w in ids]
  # Mean removal + scaling
  for method,mat in [('raw',F.normalize(self.ss[c].float())@F.normalize(self.sa).T),('center',F.normalize(self.ss[c].float()-self.mu)@self.se.T)]:
   print(method,len(self.a),len(self.c),self.smean.norm(),self.mu.norm())
   d,ix=mat.topk(5)
   for i,w in enumerate(words):
    print(w, [self.st.decode([z]) for z in ids[i]],round(d[i,0].item(),2),' '.join(self.a[j][1:] for j in ix[i]))
if __name__=='__main__': Align().nearest()
