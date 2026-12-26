from bridge import *
from safetensors.torch import load_file
class Decoder:
 def __init__(self,path):
  self.path=path
  self.tok=tok(path)
  cfg=json.loads((path/'config.json').read_text())
  self.w={k[6:]:v.float() if 'norm' in k else v for k,v in load_file(path/'model.safetensors').items() if k.startswith('model.')}
  self.E=self.w['embed_tokens.weight']
  self.H=cfg['num_attention_heads'];self.K=cfg['num_key_value_heads'];self.L=cfg['num_hidden_layers']
  self.d=cfg['hidden_size']//self.H;self.eps=cfg['rms_norm_eps']
  freq=cfg['rope_theta']**(-t.arange(0,self.d,2).float()/self.d)
  an=t.outer(t.arange(2048),freq).repeat(1,2)
  self.cs=an.cos().bfloat16();self.sn=an.sin().bfloat16()
 def norm(self,x,name):
  x=x.float()
  return x*t.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.w[name+'.weight']
 def layer(self,i,x):
  a='layers.'+str(i)+'.';b=a+'self_attn.';B,T,D=x.shape
  def linear(y,n):
   return F.linear(y.bfloat16(),self.w[n+'.weight'],self.w.get(n+'.bias'))
  def rope(v):
   u,w=v.chunk(2,-1)
   return v*self.cs[:T]+t.cat([-w,u],-1)*self.sn[:T]
  z=self.norm(x,a+'input_layernorm').bfloat16()
  def qkv(c):
   return linear(z,b+c+'_proj').view(B,T,-1,self.d).transpose(1,2)
  q,k,v=rope(qkv('q')),rope(qkv('k')),qkv('v')
  r=self.H//self.K
  att=F.scaled_dot_product_attention(q,k.repeat_interleave(r,1),v.repeat_interleave(r,1),is_causal=True)
  x=x+linear(att.transpose(1,2).reshape(B,T,D),b+'o_proj').float()
  z=self.norm(x,a+'post_attention_layernorm').bfloat16()
  return x+linear(F.silu(linear(z,a+'mlp.gate_proj'))*linear(z,a+'mlp.up_proj'),a+'mlp.down_proj').float()
 def batch(self,x,n):
  for i in range(self.L): x=self.layer(i,x)
  return self.norm(x[t.arange(len(n)),n-1],'norm')
 def emb(self,s):
  return self.E[self.tok.encode(s).ids].float()
 def score(self,xs,words,b=512,hidden=False):
  out=[]; idx=sorted(range(len(xs)),key=lambda i:len(xs[i]))
  wid=[self.tok.encode(w).ids for w in words]
  if max(map(len,wid))>1:raise ValueError((words,wid))
  W=self.E[[j[0] for j in wid]].float()
  n=0
  while n<len(idx):
   nxt=n+1
   while nxt<len(idx) and (nxt+1-n)*len(xs[idx[nxt]])<=b:nxt+=1
   x=[xs[i] for i in idx[n:nxt]]
   z=t.nn.utils.rnn.pad_sequence(x,batch_first=True)
   h=self.batch(z,t.tensor(list(map(len,x))))
   out.append(h if hidden else h@W.T)
   n=nxt
  return t.cat(out)[np.argsort(idx)]
if __name__=='__main__':
 model=Decoder(dst)
 x=model.emb('Question: Great\nAnswer:')
 for nb in [32,64,96]:
  tic=time.monotonic();y=model.score([x]*nb,[' nice',' bad'],512)
  print(y[:2], len(x)*nb,time.monotonic()-tic)
 for task in [[' positive',' negative',' happy',' sad',' bad',' good',' great',' excellent',' terrible',' poor',' liked',' hated',' satisfied',' disappointed',' yes',' no',' 1',' 5'],[' alarm',' audio',' calendar',' food',' time',' email',' general',' home',' list',' music',' news',' play',' question',' restaurant',' social',' delivery',' travel',' weather']]:
  for p in (src,dst):
   tk=tok(p)
   print(p,[(s,tk.encode(s).tokens) for s in task if len(tk.encode(s).ids)>1])
