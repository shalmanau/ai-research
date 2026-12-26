"""Small fixed-loop decoder, independent inference path with explicit activation access."""
from texts import *
import math
import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file

def weights(tag,name,dev,dtype):
    f=get(tag,name)
    print(tag,name,sha(f),flush=True)
    return {k:v.to(device=dev,dtype=t.float32 if 'norm' in k else dtype) for k,v in load_file(f).items()}
def phases(d,theta,T,dev,scaling=None):
    freq=1./(theta**(t.arange(0,d,2,device=dev).float()/d))
    if scaling is not None:
        assert scaling['rope_type']=='llama3'
        L=scaling['original_max_position_embeddings']
        factor,low,high=scaling['factor'],scaling['low_freq_factor'],scaling['high_freq_factor']
        smooth=((L/(2*math.pi)*freq-low)/(high-low)).clamp(0.,1.)
        freq=freq*(smooth+(1.-smooth)/factor)
    z=t.outer(t.arange(T,device=dev).float(),freq)
    return z.cos(),z.sin()

def att(q,k,v,c,s,d,adjacent=False):
    B,T=q.shape[:2];c=c[:T].to(q.dtype);s=s[:T].to(q.dtype)
    def split(z):return z.view(B,T,-1,d).transpose(1,2)
    def rotate(z):
        if adjacent:
            x,y=z[...,0::2],z[...,1::2]
            return t.stack((x*c-y*s,y*c+x*s),-1).flatten(-2)
        x,y=z.chunk(2,-1)
        return t.cat([x*c-y*s,y*c+x*s],-1)
    Q=rotate(split(q));K=rotate(split(k));V=split(v)
    r=Q.shape[1]//K.shape[1]
    if r>1:K=K.repeat_interleave(r,1);V=V.repeat_interleave(r,1)
    return F.scaled_dot_product_attention(Q,K,V,is_causal=True).transpose(1,2).reshape(B,T,-1)
class Stories:
    tag='stories';L=8;lead=2;core=2;tail=2;d=64;eps=1.e-6;D=768
    def __init__(self,dev='cpu',dtype=t.float32):
        self.dev=dev;self.dtype=dtype
        self.tok=Tokenizer.from_file(str(get(self.tag,'tokenizer.json')))
        self.w=weights(self.tag,'model.safetensors',dev,dtype)
        self.E=self.w['tok_emb.weight'];self.head=self.w['lm_head.weight']
        self.cs,self.sn=phases(self.d,10000.,512,dev)
        z=-math.log(10000.)*t.arange(self.D//2,dtype=t.float32,device=dev)/(self.D//2)
        a=t.outer(t.arange(64,dtype=t.float32,device=dev),z.exp())
        self.hint=t.stack([a.sin(),a.cos()],-1).reshape(len(a),self.D)
    def linear(self,x,name):
        return F.linear(x.to(self.dtype),self.w[name+'.weight'],self.w.get(name+'.bias'))
    def norm(self,x,name):
        return F.rms_norm(x.float(),(x.shape[-1],),self.w[name+'.weight'],self.eps)
    def group(self,x,prefix):
        for i in range(2):
            stem=prefix+'.'+str(i)+'.'
            y=self.norm(x,stem+'norm1')
            q,k,v=self.linear(y,stem+'attn.qkv').chunk(3,-1)
            x=x+self.linear(att(q,k,v,self.cs,self.sn,self.d),stem+'attn.proj').float()
            y=self.norm(x,stem+'norm2')
            u=F.silu(self.linear(y,stem+'mlp.gate'))*self.linear(y,stem+'mlp.up')
            x=x+self.linear(u,stem+'mlp.down').float()
        return x
    def enter(self,ids):
        z=self.group(self.E[ids].float(),'prelude')
        return z,self.linear(z,'inject').float()
    def step(self,h,anchor,i):
        return self.group(h+self.hint[i],'core')+anchor
    def exit(self,x):
        return self.norm(self.group(x,'coda'),'norm_f')
    def unembed(self,h):
        return F.linear(h.to(self.dtype),self.head).float()
    def trajectory(self,ids,K=None):
        h,p=self.enter(ids)
        states=[h]
        for j in range(self.L if K is None else K):
            states.append(self.step(states[-1],p,j))
        return states,p
if __name__=='__main__':
    t.set_num_threads(1)
    m=Stories();z=t.as_tensor(tokens(m,'storydev',2,128))
    with t.inference_mode():
        xs,_=m.trajectory(z)
        for k in (8,4,2):
            p=m.unembed(m.exit(xs[k]))[:,:-1].log_softmax(-1)
            print(k,float(-p.gather(2,z[:,1:,None]).mean()),flush=True)
