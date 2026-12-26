"""Independent inference for the two ByteDance/Ouro-Thinking checkpoints.

Original weights, four RMS-normalized iterations, full final head. Only the
answer *probe* sees an altered prefix. No downloaded model code is executed.
"""
import os,json,time
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
from safetensors import safe_open
t.set_num_threads(1)

def normed(x,w):
    y=x.float()
    return ((y*t.rsqrt((y*y).mean(-1,keepdim=True)+1e-6)).to(x.dtype)*w)

def spin(x,cos,sin):
    a,b=x.chunk(2,-1)
    return x*cos+t.cat((-b,a),dim=-1)*sin

def reflect(a,b):
    # Mirror b about the line through a. In the zero vector case take -b.
    f=a.float();g=b.float()
    s=(f*g).sum(-1,keepdim=True)/(f*f).sum(-1,keepdim=True).clamp_min(1.e-20)
    return (2*s*f-g).to(b.dtype)

class Weights:
    def __init__(self,folder=None,device='cpu',dtype=t.float32,*,seed=91,fuse=False):
        self.dev=t.device(device)
        self.dtype=dtype
        if folder is None:
            self.H=3;self.D=16;self.L=2;self.R=4;self.W=48;self.V=281;self.F=80
            gen=t.Generator().manual_seed(seed)
            def w(k,shape):
                v=t.randn(*shape,generator=gen)*(.1 if len(shape)>1 else .05)
                if 'norm' in k:v+=1.
                return v.to(device=device,dtype=dtype)
        else:
            p=Path(folder)
            cfg=json.loads((p/'config.json').read_text())
            self.H=cfg['num_attention_heads'];self.D=cfg['head_dim']
            self.L=cfg['num_hidden_layers'];self.R=cfg['total_ut_steps']
            self.W=cfg['hidden_size'];self.V=cfg['vocab_size'];self.F=cfg['intermediate_size']
            assert self.H==cfg['num_key_value_heads'] and self.W==self.H*self.D
            assert cfg['rope_theta']==1e6 and self.R==4 and cfg['hidden_act']=='silu'
            assert cfg['rms_norm_eps']==1e-6 and not cfg['use_sliding_window']
            sf=safe_open(str(p/'model.safetensors'),framework='pt',device='cpu')
            def w(k,shape):
                a=sf.get_tensor(k)
                assert a.shape==tuple(shape),(k,a.shape)
                return a.to(device=device,dtype=dtype)
        D,W,V,I=self.D,self.W,self.V,self.F
        self.E=w('model.embed_tokens.weight',(V,W))
        self.O=w('lm_head.weight',(V,W))
        self.N=w('model.norm.weight',(W,))
        self.gw=w('model.early_exit_gate.weight',(1,W)).float()
        self.gb=w('model.early_exit_gate.bias',(1,)).float()
        self.layers=[]
        for i in range(self.L):
            def get(k,size):return w(f'model.layers.{i}.{k}.weight',size)
            def coll(aa):return t.cat(aa,0) if fuse else aa
            qkv=coll([get('self_attn.'+z+'_proj',(W,W)) for z in 'qkv'])
            o=get('self_attn.o_proj',(W,W))
            gu=coll([get('mlp.'+z+'_proj',(I,W)) for z in ('gate','up')])
            d=get('mlp.down_proj',(W,I))
            norms=[get(n,(W,)) for n in ('input_layernorm','input_layernorm_2',
                                         'post_attention_layernorm','post_attention_layernorm_2')]
            self.layers.append((qkv,o,gu,d,*norms))
        self.fuse=fuse
        freq=t.arange(0,D,2,device=device).float()/D
        angle=t.outer(t.arange(4096,device=device).float(),1./(1.e6**freq)).repeat(1,2)
        self.rot=t.stack((angle.cos(),angle.sin()),dim=1).to(dtype)
    def logits(self,x):
        return F.linear(x,self.O).float()

class Store:
    def __init__(self,m,batch,capacity):
        self.m=m;self.C=capacity;self.B=batch
        self.kv=t.zeros((m.R,m.L,2,batch,m.H,capacity,m.D),device=m.dev,dtype=m.dtype)
        self.indices=t.arange(capacity,device=m.dev)
        self.rows=t.arange(batch,device=m.dev)
    def bytes(self):return self.kv.numel()*self.kv.element_size()
    def probe_slot(self,mode,slot=0):
        # Clone BEFORE writing, to make the shift simultaneous.
        a=self.kv[:,:,:,:,:,slot,:]
        saved=a.clone()
        prev,nxt=saved[:-1],saved[1:]
        if mode=='mirror':
            a[:-1].copy_(reflect(prev,nxt))
        elif mode=='k':
            a[:-1,:,0].copy_(nxt[:,:,0])
        elif mode=='v':
            a[:-1,:,1].copy_(nxt[:,:,1])
        elif mode=='shift':
            a[:-1].copy_(nxt)
        elif mode=='same':
            a.copy_(saved)
        else:
            raise ValueError(mode)
        return a,saved
    def read(self,ids,start=None,*,detail=False,steer=None,record=False):
        """Right-padded prefill if start is None, otherwise each row appends
        at its own position. Junk after its cursor is permanently masked."""
        m=self.m;B,T=ids.shape
        assert B==self.B and T<=self.C
        prompt=start is None
        pos=self.indices[:T][None] if prompt else start[:,None]+self.indices[:T]
        cs,sn=m.rot[pos].unbind(dim=-2)
        cs=cs[:,None];sn=sn[:,None]
        # use -inf for future positions, including any previous discarded branch
        if not prompt:
            index=pos[:,None,:,None].expand(B,m.H,T,m.D)
            valid=self.indices[None,None,None,:]<=pos[:,None,:,None]
        x=m.E[ids]
        trail=[];masses=[]
        for step in range(m.R):
            for j,(qkv,o,gu,down,ni,no,nf,nz) in enumerate(m.layers):
                y=normed(x,ni)
                q,k,v=(F.linear(y,qkv).chunk(3,-1) if m.fuse else (F.linear(y,w) for w in qkv))
                q=spin(q.view(B,T,m.H,m.D).transpose(1,2),cs,sn)
                k=spin(k.view(B,T,m.H,m.D).transpose(1,2),cs,sn)
                v=v.view(B,T,m.H,m.D).transpose(1,2)
                ck,cv=self.kv[step,j].unbind(0)
                if prompt:
                    ck[:,:,:T].copy_(k);cv[:,:,:T].copy_(v)
                    y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
                else:
                    ck.scatter_(2,index,k);cv.scatter_(2,index,v)
                    y=F.scaled_dot_product_attention(q,ck,cv,attn_mask=valid)
                    if record:
                        a=(q[:,:,-1:,:].float()@ck.transpose(-1,-2).float())*(m.D**-.5)
                        u=a.masked_fill(~valid[:,:,-1:,:],-t.inf).softmax(-1)
                        masses.append(u[:,:,0,:4].mean(1))
                x=x+normed(F.linear(y.transpose(1,2).reshape(B,T,m.W),o),no)
                y=normed(x,nf)
                g,u=F.linear(y,gu).chunk(2,-1) if m.fuse else (F.linear(y,w) for w in gu)
                x=x+normed(F.linear(F.silu(g)*u,down),nz)
                if steer is not None and step*m.L+j==steer[0]:
                    x[:,-1]+=steer[1]
            x=normed(x,m.N)
            if detail:trail.append(x[:,-1])
        if detail:
            return t.stack(trail), (t.stack(masses).mean(0) if record else None)
        return x
    def process(self,inputs):
        m=self.m;lengths=t.tensor([len(row) for row in inputs],device=m.dev)
        x=t.nn.utils.rnn.pad_sequence([t.as_tensor(d,device=m.dev,dtype=t.long) for d in inputs],batch_first=True)
        h=self.read(x)
        return lengths,m.logits(h[self.rows,lengths-1]).argmax(-1)
    def advance(self,token,pos):
        h=self.read(token[:,None],pos)
        return self.m.logits(h[:,0]).argmax(-1)

class Decode:
    """Capture a single-token kernel on the active non-default stream."""
    def __init__(self,store,graph=False):
        self.s=store;self.g=None
        if graph and store.m.dev.type=='cuda':
            self.token=t.ones(store.B,device=store.m.dev,dtype=t.long)
            self.pos=self.token.clone()
            for _ in range(3):store.advance(self.token,self.pos)
            t.cuda.synchronize(store.m.dev)
            self.g=t.cuda.CUDAGraph()
            with t.cuda.graph(self.g,stream=t.cuda.current_stream(store.m.dev)):
                self.y=store.advance(self.token,self.pos)
    def __call__(self,token,pos):
        if self.g is None:return self.s.advance(token,pos)
        self.token.copy_(token);self.pos.copy_(pos)
        self.g.replay()
        return self.y.clone()
