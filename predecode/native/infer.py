"""Incremental, cache-aware inference for LoopLM-Llama3Arch-2x10. No teacher at inference time.

Usage from the project directory:
python native/infer.py --schedule reports/native/schedule/8-noise-separate-24.npz --text "Alice opened the door and"
"""
import torch as t
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import math
class Runtime:
    def __init__(self,m,table=None,k=None,cue='normal',start=3):
        self.m=m
        assert cue in ('normal','radius','lead')
        assert m.tag=='llama' and m.core==2 and m.lead==m.tail==0
        self.k=len(table) if table is not None else (m.L if k is None else k)
        assert k is None or k==self.k
        if table is None:table=np.ones((self.k,4,2))
        if t.is_tensor(table):table=table.detach().cpu().numpy()
        a=np.array(table,dtype='f',copy=True)
        assert a.shape==(self.k,4,2) and np.isfinite(a).all() and (a>0).all()
        assert 1<=self.k<=m.L
        self.rates=a.tolist()
        self.cue=cue;self.start=start;self.fraction=1.
        if cue=='radius':
            assert 0<=start<self.k
            self.fraction=(self.k-start)/(m.L-start)
        self.nkv=m.w['model.layers.layers.0.self_attn.k_proj.weight'].shape[0]//m.d
        self.layers=['model.layers.layers.'+str(i)+'.' for i in range(2)]
        self.cache=None;self.p=0
    def allocate(self,batch,length):
        m=self.m;assert 1<=length<=len(m.cs)
        self.cache=t.empty((self.k,2,2,batch,self.nkv,length,m.d),device=m.dev,dtype=m.dtype)
        self.p=0
        return self
    def cache_bytes(self):
        return self.cache.element_size()*self.cache.numel()
    def rewind(self):
        self.p=0
    @staticmethod
    def add(x,res,rates,begin):
        first,rest=rates
        if begin>0 or first==rest:
            return x+res if rest==1. else t.add(x,res,alpha=rest)
        if x.shape[1]==1:return t.add(x,res,alpha=first)
        y=t.add(x,res,alpha=rest)
        y[:,0]=t.add(x[:,0],res[:,0],alpha=first)
        return y
    @t.inference_mode()
    def consume(self,ids):
        """One prefix, then single-token or arbitrary contiguous chunks. Return normalized hidden states."""
        m=self.m;B,T=ids.shape
        begin=self.p;end=begin+T
        assert self.cache is not None and B==self.cache.shape[3] and 0<T and end<=self.cache.shape[-2]
        cs=m.cs[begin:end].to(m.dtype);sn=m.sn[begin:end].to(m.dtype)
        def rotate(x):
            a,b=x.chunk(2,-1)
            return t.cat([a*cs-b*sn,a*sn+b*cs],-1)
        bias=None
        if begin and T>1:
            bias=t.arange(end,device=m.dev)[None,:]<=t.arange(begin,end,device=m.dev)[:,None]
        h=m.E[ids].float()
        if begin==0 and self.cue=='lead':
            a=h[:,:1]
            for i in range(m.L-self.k):a=m.step(a,None,i)
            h=t.cat([a,h[:,1:]],1)
        for i in range(self.k):
            if self.cue=='radius' and i==self.start:h=h*self.fraction
            for j,s in enumerate(self.layers):
                y=m.norm(h,s+'input_layernorm')
                q,k,v=[m.linear(y,s+'self_attn.'+z+'_proj').view(B,T,-1,m.d).transpose(1,2) for z in 'qkv']
                q=rotate(q);k=rotate(k)
                ck,cv=self.cache[i,j].unbind(0)
                ck[:,:,begin:end].copy_(k);cv[:,:,begin:end].copy_(v)
                if begin:k=ck[:,:,:end];v=cv[:,:,:end]
                r=q.shape[1]//self.nkv
                a=F.scaled_dot_product_attention(q,k.repeat_interleave(r,1),v.repeat_interleave(r,1),
                       is_causal=(begin==0 and T>1),attn_mask=bias).transpose(1,2).reshape(B,T,-1)
                h=self.add(h,m.linear(a,s+'self_attn.o_proj').float(),self.rates[i][2*j],begin)
                y=m.norm(h,s+'post_attention_layernorm')
                u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
                h=self.add(h,m.linear(u,s+'mlp.down_proj').float(),self.rates[i][2*j+1],begin)
        self.p=end
        return m.exit(h)
    @t.inference_mode()
    def step(self,ids):
        return self.m.unembed(self.consume(ids)[:,-1]).argmax(-1,keepdim=True)
    @t.inference_mode()
    def generate(self,prompt,count,eos=None):
        assert count>=1 and prompt.shape[1]>0
        self.allocate(len(prompt),prompt.shape[1]+count-1)
        x=prompt;out=[]
        for _ in range(count):
            x=self.step(x);out.append(x)
            if eos is not None and (x==eos).all():break
        return t.cat(out,1)
def fromfile(file):
    with np.load(file,allow_pickle=False) as a:
        assert int(a['role'])==0 and str(a['mode']) not in ('turn','layer','second')
        return a['table'].copy()
def main():
    from llama import Llama
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--schedule',default=None)
    parser.add_argument('--text',required=True)
    parser.add_argument('--tokens',default=32,type=int)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--threads',default=1,type=int)
    a=parser.parse_args();t.set_num_threads(a.threads)
    model=Llama(a.device)
    prompt=t.tensor([model.tok.encode(a.text,add_special_tokens=False).ids],device=a.device,dtype=t.long)
    r=Runtime(model,fromfile(a.schedule) if a.schedule else None)
    generated=r.generate(prompt,a.tokens)
    print(model.tok.decode(generated[0].tolist()))
if __name__=='__main__':main()
