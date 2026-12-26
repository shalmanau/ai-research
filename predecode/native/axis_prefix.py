"""BO. Read the dynamics of one extra, content-free position. No task is accessed here."""
import os,sys,time,json,csv,math,gc
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from safetensors import safe_open
from ouro_stream import core
from source import get

def filename():
    return Path(os.getenv('OURO_CACHE','cache/bn-assets'))
def lowmem(directory):
    """Pinned IFM format. Keep the two 385M endpoint matrices memory mapped."""
    cfg,meta=core.metadata('ouro',directory)
    path=core.fetch(core.root('ouro')+core.SHARD,directory/core.SHARD,core.SPECS['ouro'][1],core.NBYTES)
    layout=core.shapes(cfg)
    with safe_open(str(path),framework='pt',device='cpu') as src:
        assert set(src.keys())==set(layout)
        def value(name):
            v=src.get_tensor(name)
            assert v.dtype==t.bfloat16 and tuple(v.shape)==layout[name]
            # The frozen model builder infers the arithmetic dtype for its rotary
            # table from the embedding dtype. Use an FP32 prototype for construction.
            if name=='embed.weight':return v[:1].float()
            return v if name=='output.output.weight' else v.float()
        m=core.Model('ouro',cfg,value,(0,28,4,0))
        m.embedding=src.get_tensor('embed.weight')
    return m

class Single:
    """Common position-zero recurrence. RoPE is the identity here."""
    def __init__(self,tag,model=None):
        self.tag=tag
        self.D=1536;self.copies=4
        if tag=='ouro':
            m=lowmem(filename()) if model is None else model
            self.E=m.embedding;self.layers=m.blocks
            self.d=m.d;self.H=m.H;self.G=m.G;self.eps=m.eps;self.L=m.L;self.short=3;self.upper=250000
            self.primary=m
        elif tag=='muon':
            if model is not None:
                v=model.w.__getitem__;self.primary=model
            else:
                ctx=safe_open(str(get('llama','model.safetensors')),framework='pt',device='cpu')
                v=ctx.get_tensor
            self.E=v('model.embed_tokens.weight')
            self.layers=[]
            for j in [0,1]:
                W=lambda k:v(f'model.layers.layers.{j}.'+k+'.weight').float()
                self.layers.append((W('input_layernorm'),t.cat([W('self_attn.'+x+'_proj') for x in 'qkv']),
                    W('self_attn.o_proj'),W('post_attention_layernorm'),t.cat([W('mlp.'+x+'_proj') for x in ('gate','up')]),W('mlp.down_proj')))
            self.d=128;self.H=12;self.G=3;self.eps=1.e-5;self.L=10;self.short=8;self.upper=128000
        else:raise KeyError(tag)
        assert self.H==4*self.G and self.H*self.d==self.D
        self.dev=self.E.device
    def initialize(self,n,seed=522069):
        ids=np.random.default_rng(seed).choice(self.upper,n,replace=False)
        return self.E[t.tensor(ids,device=self.dev)].float()
    def step(self,x,record=None):
        size=self.G*self.d
        for nw,qkv,wo,fw,fc13,fc2 in self.layers:
            y=core.rms(x,nw,self.eps)
            if record is None:v=F.linear(y,qkv[-size:])
            else:
                k,v=F.linear(y,qkv[-2*size:]).chunk(2,-1)
                record.append(t.stack([k,v],1))
            attended=v.reshape(len(x),self.G,self.d).repeat_interleave(self.copies,dim=1).flatten(1)
            u=x+F.linear(attended,wo)
            a,b=F.linear(core.rms(u,fw,self.eps),fc13).chunk(2,-1)
            x=u+F.linear(F.silu(a)*b,fc2)
        return x
    def roll(self,x,n):
        states=[x];stats=[]
        for j in range(n):
            history=[]
            states.append(self.step(states[-1],history))
            stats.append(t.stack(history,1))
        return t.stack(states,1),t.stack(stats,1)

def bf(s):return float(t.tensor(float(s),dtype=t.bfloat16))
def top(v):return t.argsort(v.abs(),descending=True,stable=True)
def plans(single):
    x=single.initialize(64)
    h=single.step(single.step(x))
    return h.mean(0),h, single.E[17].float()
def sparse(q,topk=1,match=False):
    idx=top(q)[:topk];v=t.zeros_like(q);v[idx]=q[idx]
    if match:v*=q.norm()/v.norm()
    return v.bfloat16().float()
def baseline(q,ord17):
    return {'avg':q,'round':q.bfloat16().float(),'one':sparse(q),'norm':sparse(q,1,True),
            'flip':-sparse(q),'zero':t.zeros_like(q),'other':sparse(q).roll(643),'token':ord17}
def rowbank(q,ord17):
    s=baseline(q,ord17)
    for num in (2,4,8,16,32,64,128,256,512,1024):
        for cond in [False,True]:
            s[f'axis{num}'+('-r' if cond else '')]=sparse(q,num,cond)
    for j in range(8):
        for power in range(-4,5):
            ix=top(q)[j].item()
            x=t.zeros_like(q)
            x[ix]=bf(math.copysign(q.norm().item(),q[ix])*2.**power)
            s[f'top{j}@{power}']=x
    return s
def library(h):
    x=h.mean(0)
    mag=x.norm();ax=top(x)
    energy=(x[ax]/mag).square().cumsum(0).tolist()
    return dict(norm=float(mag),average_individual=float(h.norm(dim=-1).mean()),
                mean_cos=float(F.cosine_similarity(h,x[None]).mean()),unit=int(ax[0]),coef=float(x[ax[0]]),
                per_sample_same=int((h.abs().argmax(-1)==ax[0]).sum()),**{f'part{n}':energy[n-1] for n in [1,2,4,8,16,32,64]})
def emit(path,rows):
    with open(path,'w') as f:
        d=csv.DictWriter(f,fieldnames=rows[0]);d.writeheader();d.writerows(rows)

def difference(z,msg):
    # Compare time-ordered trajectories to the first, the dense mean.
    h0=z[:1,1:];m0=msg[:1]
    h=z[:,1:]
    direction=1-F.cosine_similarity(h,h0,-1)
    radius=(h.norm(dim=-1)/h0.norm(dim=-1)-1).abs()
    distance=(msg-m0).square().sum(-1)/m0.square().sum(-1).clamp(min=1e-8)
    assert distance.ndim==4 and distance.shape[3]==2
    return dict(key_error=distance[...,0].mean((1,2)),value=distance[...,1].mean((1,2)),
                state=direction.mean(1),radius=radius.mean(1),end=direction[:,-1],
                joint=distance.mean((1,2,3)),
                later=distance[:,1:].mean((1,2,3)))
@t.inference_mode()
def run(tag,root):
    tic=time.monotonic();print(tag,'load',flush=True)
    obj=Single(tag)
    x=obj.initialize(64);print(tag,'ready',round(time.monotonic()-tic,2),flush=True)
    s=[x];records=[]
    for j in range(obj.L+2):
        s.append(obj.step(s[-1]))
        r=library(s[-1]);records.append(dict(model=tag,step=j+1,**r))
        print(tag,j+1,r['unit'],r['per_sample_same'],np.round([r[k] for k in ('coef','norm','mean_cos','part1','part4','part32')],5),flush=True)
    emit(root/(tag+'-autonomous.csv'),records)
    q=s[2].mean(0);snippets=rowbank(q,obj.E[17].float())
    v=t.stack(list(snippets.values()))
    stamps,msg=obj.roll(v,obj.short)
    vals=difference(stamps,msg)
    out=[]
    for j,key in enumerate(snippets):
        coords=(v[j]!=0).nonzero().flatten()
        out.append(dict(model=tag,key=key,nonzero=len(coords),index=int(coords[0]) if len(coords)==1 else '',
                  inputnorm=float(v[j].norm()),**{k:float(a[j]) for k,a in vals.items()}))
    emit(root/(tag+'-signal.csv'),out)
    np.savez_compressed(root/(tag+'-candidate.npz'),labels=list(snippets),embeddings=v.cpu().numpy(),q=q.cpu().numpy())
    assert t.isfinite(msg).all() and t.isfinite(stamps).all()
    if tag=='ouro':
        ref=obj.primary.step(x[:4,None])[:,0]
        rel=float((ref-s[1][:4]).norm()/ref.norm())
        assert rel<.0002,rel
        print('reference rel',rel)
    print(tag,'done seconds',round(time.monotonic()-tic,2),flush=True)
    for e in out[:8]:print(e['key'],e['nonzero'],e['index'],np.round([e[k] for k in ['inputnorm','key_error','value','joint','later','end'] if k in e],5))
    print('best one-sparse',min((r for r in out if r['nonzero']==1),key=lambda r:r['joint']))
if __name__=='__main__':
    t.set_num_threads(1)
    dest=Path('reports/native/axis');dest.mkdir(parents=True,exist_ok=True)
    for tag in sys.argv[1:] or ('muon','ouro'):run(tag,dest);gc.collect()
