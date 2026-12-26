"""Independent FP32 Qwen verifier. There is NO training or generation with downloaded Python code."""
import json,math
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
class Engine:
    def __init__(self,root,cap=480,device='cpu',dtype=t.float32):
        root=Path(root);self.device=device;self.dtype=dtype
        a=json.loads((root/'config.json').read_text())
        self.h=h=a['num_attention_heads'];self.k=k=a['num_key_value_heads'];self.width=w=a['hidden_size']
        self.d=d=a.get('head_dim',w//h);self.l=a['num_hidden_layers'];self.cap=cap;self.eps=a['rms_norm_eps']
        assert w==h*d and h%k==0 and a['hidden_act']=='silu' and not a.get('use_sliding_window')
        self.eos={a['eos_token_id'],151643}
        assert a['eos_token_id']==151645
        self.cache=t.zeros(self.l,2,k,cap,d,device=device,dtype=dtype)
        self.index=t.arange(cap,device=device)
        self.mask=self.index[None,:]<=self.index[:,None]
        angles=1./(a['rope_theta']**(t.arange(0,d,2,device=device).float()/d))
        phase=t.outer(self.index.float(),angles).repeat(1,2)
        self.cos=phase.cos().to(dtype);self.sin=phase.sin().to(dtype)
        layers=[]
        with safe_open(root/'model.safetensors',framework='pt',device='cpu') as src:
            def get(x):return src.get_tensor('model.'+x).to(device=device,dtype=dtype)
            self.E=get('embed_tokens.weight')
            self.N=get('norm.weight')
            self.U=self.E if a['tie_word_embeddings'] else src.get_tensor('lm_head.weight').to(device=device,dtype=dtype)
            for i in range(self.l):
                read=lambda name:get(f'layers.{i}.'+name+'.weight')
                qkv=lambda kind:t.cat([get(f'layers.{i}.self_attn.{j}_proj.'+kind) for j in ('q','k','v')])
                gu=t.cat([read('mlp.'+j+'_proj') for j in ['gate','up']])
                layers.append((read('input_layernorm'),qkv('weight'),qkv('bias'),read('self_attn.o_proj'),
                               read('post_attention_layernorm'),gu,read('mlp.down_proj')))
        self.layers=layers;self.sizes=(w,k*d,k*d)
    def norm(self,x,n):
        z=x.float()
        return (z*t.rsqrt(z.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*n
    def forward(self,ids,start,prefill=False):
        length=ids.numel();end=start+length
        assert start>=0 and length>0 and end<=self.cap
        x=self.E[ids]
        co=self.cos[start:end];si=self.sin[start:end]
        def rope(a):
            p,q=a.chunk(2,-1)
            return a*co+t.cat((-q,p),-1)*si
        for i,(na,qkv,qkvb,o,nm,gu,dn) in enumerate(self.layers):
            q,k,v=F.linear(self.norm(x,na),qkv,qkvb).split(self.sizes,-1)
            q=rope(q.view(length,self.h,self.d).transpose(0,1))
            k=rope(k.view(length,self.k,self.d).transpose(0,1))
            v=v.view(length,self.k,self.d).transpose(0,1)
            ck,cv=self.cache[i].unbind(0)
            ck[:,start:end].copy_(k);cv[:,start:end].copy_(v)
            if prefill:
                assert start==0
                rk,rv=k,v
            else:rk,rv=ck,cv
            h=self.h//self.k
            att=F.scaled_dot_product_attention(q[None],rk.repeat_interleave(h,0)[None],
                    rv.repeat_interleave(h,0)[None],attn_mask=None if prefill else self.mask[start:end],is_causal=prefill)
            x=x+F.linear(att[0].transpose(0,1).reshape(length,self.width),o)
            g,u=F.linear(self.norm(x,nm),gu).chunk(2,-1)
            x=x+F.linear(F.silu(g)*u,dn)
        if prefill:return None
        return F.linear(self.norm(x,self.N),self.U).float()
    def prompt(self,p):
        if len(p)>1:self.forward(t.tensor(p[:-1],dtype=t.long,device=self.device),0,True)
    def predict(self,words,t0):
        ids=t.tensor(words,dtype=t.long,device=self.device)
        return self.forward(ids,t0).argmax(-1).tolist()
