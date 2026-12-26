"""Finite-difference training and matched baselines for a frozen-vocabulary recurrent decoder."""
from common import *
import time, math, resource
from dataclasses import dataclass,asdict
import torch as t
from torch.nn import functional as F
from torch import nn
from network import Decoder, Config, rotate
from train import digest

t.set_num_threads(1)
t.set_num_interop_threads(1)

@dataclass(frozen=True)
class Plan:
    arm:str='jac'
    seed:int=21713
    n:int=128
    exposures:int=512
    batch:int=16
    lr:float=.00025
    eps:float=.10
    gain:float=.50
    weight:float=1.
    retain:int=8
    rename:bool=False
    def key(self):
        return f'{self.arm}{"-r" if self.rename else ""}-{self.n}-{self.exposures}-{self.seed}'
def tensorize(d):
    return {k:t.from_numpy(a).bool() if a.dtype==bool else t.from_numpy(a).long() for k,a in d.items()}
def signal(seed,x):
    g=t.Generator().manual_seed(seed)
    return t.empty((*x.shape,192)).bernoulli_(.5,generator=g).mul_(2).sub_(1)
def takeh(h,ix):
    return h[t.arange(len(h)).view(len(h),*([1]*(ix.ndim-1))),ix]

class Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        t.manual_seed(cfg.seed)
        self.cfg=cfg
        self.m=Decoder(Config())
        base=AD/f'fixed-4-{cfg.seed}'
        self.m.load_state_dict(t.load(base.with_suffix('.pt'),map_location='cpu',weights_only=True))
        self.base_digest=digest(self.m)
        assert self.base_digest==json.loads(base.with_suffix('.json').read_text())['result']
        self.m.embedding.requires_grad_(False)
        for p in (self.m.time,self.m.level,self.m.prefix):p.requires_grad_(False)
        self.in_scale=self.m.embedding.weight.square().mean().sqrt().item()
        if cfg.arm=='copy':
            # A lightweight CP mixture, modelled on arXiv:2610.19247 eq. 7.
            self.cp=nn.ModuleDict(dict(q=nn.Linear(192,64,bias=False),k=nn.Linear(192,64,bias=False),
                                       gate=nn.Linear(192,1,bias=False)))
            self.sink=nn.Parameter(t.zeros(64))
            for p in self.cp.parameters():nn.init.normal_(p,0.,.02)
        with t.no_grad():
            b=tensorize(load('train',min(64,cfg.n)))
            h=self.forward(b['x'])
            self.out_scale=takeh(h,b['len']-1).square().mean().sqrt().item()
    def forward(self,x,pert=None,attn=None):
        m=self.m
        h=m.enter(x)
        if pert is not None:h=h+F.pad(pert*self.in_scale,(0,0,1,0))
        for loop in range(4):
            for j,layer in enumerate(m.blocks):
                if attn is not None and loop==3 and j==1:
                    # Same rotary coordinates and Q/K as the native last block.
                    B,L,D=h.shape;H=m.cfg.heads
                    q,k,_=layer.qkv(layer.ln1(h)).reshape(B,L,3,H,D//H).transpose(1,3).unbind(2)
                    q,k=[rotate(u,m.cos[:L],m.sin[:L]) for u in (q,k)]
                    attn.append((q,k))
                h=layer(h,m.cos,m.sin)
        return h[:,1:]
    def logp(self,h,x,idx):
        r=self.m.last(takeh(h,idx))
        z=F.linear(r,self.m.embedding.weight)
        if self.cfg.arm!='copy':return z.log_softmax(-1)
        # Query and key projections read the same normalized states as the LM head.
        q=self.cp['q'](r)
        k=self.cp['k'](self.m.last(h))
        score=q@k.transpose(1,2)/8.
        score=score.masked_fill(t.arange(x.shape[1])[None,None,:]>idx[:,:,None],-t.inf)
        null=(q@self.sink/8.).unsqueeze(-1)
        dist=t.cat([score,null],dim=-1).softmax(-1)
        gate=t.sigmoid(self.cp['gate'](r)-z.logsumexp(-1,keepdim=True))
        vocab=z.softmax(-1)*(1-gate*(1-dist[:,:,-1:]))
        return vocab.scatter_add(-1,x[:,None].expand(-1,idx.shape[1],-1),gate*dist[:,:,:-1]).clamp_min(1e-30).log()

def batch_loss(model,b,step):
    c=model.cfg
    x=b['x']
    label=b['label']
    if c.rename or c.arm=='rename':
        a=x.numpy().copy()
        y=label.clone()
        for j in range(len(x)):
            p=np.flatnonzero(b['mask'][j].numpy())
            a[j],tab=renaming(a[j],p,'train',c.seed+1234567+step*c.batch+j)
            y[j]=tab[int(label[j])]
        x=t.from_numpy(a)
        label=y
    # Uniformly spread eight retention targets per context plus the supervised last word.
    g=t.Generator().manual_seed(c.seed+704353+step)
    query=b['len']-1
    extras=((t.arange(c.retain)[None]+t.rand(len(x),1,generator=g))*query[:,None]/max(1,c.retain)).long()
    idx=t.cat([query[:,None],extras],1)
    target=t.cat([label[:,None],x.gather(1,extras+1)],1)
    r=signal(c.seed+2205061+step,x)*b['mask'].unsqueeze(-1)
    B=len(x)
    pair=c.arm in ['jac','wrong','noise','inv']
    if pair:
        x=t.cat([x,x])
        idx=t.cat([idx,idx])
        target=t.cat([target,target])
    elif c.arm=='rename':
        x=t.cat([b['x'],x])
        idx=t.cat([idx,idx])
        orig=t.cat([b['label'][:,None],b['x'].gather(1,extras+1)],1)
        target=t.cat([orig,target])
    attn=[] if c.arm=='attn' else None
    h=model(x,t.cat([r,-r])*c.eps if pair else None,attn)
    aux=t.tensor(0.)
    if c.arm in ['jac','wrong','inv']:
        uq=takeh(h,idx[:,0])/model.out_scale
        diff=(uq[:B]-uq[B:])/(2*c.eps)
        rhs=c.gain*takeh(r,b['dst'] if c.arm=='wrong' else b['src'])
        if c.arm=='inv':rhs=t.zeros_like(rhs)
        aux=(diff-rhs).square().mean()
    elif c.arm=='attn':
        q,k=attn[0]
        # Supervise one head on the true source, optimizing the probability among all visible positions.
        s=(takeh(q[:,0],query+1)[:,None]@k[:,0].transpose(1,2)).squeeze(1)/8.
        s=s.masked_fill(t.arange(k.shape[2])[None]>query[:,None]+1,-t.inf)
        aux=F.cross_entropy(s,b['src']+1)
    logp=model.logp(h,x,idx)
    ce=-logp.gather(-1,target[:,:,None]).squeeze(-1)
    return ce.mean()+c.weight*aux,[float(ce[:,0].mean().detach()),float(ce.mean().detach()),float(aux.detach())],x.numel()

def fit(c,verbose=True):
    model=Model(c)
    opt=t.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=c.lr,betas=(.9,.95),weight_decay=.01)
    d=tensorize(load('train',c.n))
    assert len(d['x'])==c.n and c.exposures%c.batch==0
    rng=np.random.default_rng(c.seed+3191)
    order=np.concatenate([rng.permutation(c.n) for _ in range(math.ceil(c.exposures/c.n))])[:c.exposures]
    seq=order.reshape(-1,c.batch)
    hist=[]
    t0=time.monotonic()
    t_cpu=time.process_time()
    num=0
    for j,ix in enumerate(seq):
        b=take(d,ix)
        # Causal attention makes padded tails irrelevant. Truncate each batch consistently.
        length=int(b['len'].max())
        for col in ['x','mask']:b[col]=b[col][:,:length]
        warm=max(2,len(seq)//20)
        frac=max(0,(j-warm)/(max(1,len(seq)-warm)))
        lr=c.lr*min(1.,(j+1)/warm)*(.1+.45*(1+math.cos(math.pi*frac)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,stats,tokens=batch_loss(model,b,j)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        num+=tokens
        hist.append([j+1,lr,*stats,float(grad),time.monotonic()-t0])
        if verbose and (j in [0,4,19] or (j+1)%40==0 or j+1==len(seq)):
            print(c.key(),*map(lambda a:round(a,5),hist[-1]),flush=True)
    stats=dict(plan=asdict(c),order_hash=rowhash(order),x_scale=model.in_scale,y_scale=model.out_scale,
               trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),initial=model.base_digest,
               cpu=time.process_time()-t_cpu,seconds=time.monotonic()-t0,padded_tokens=num,seed=c.seed,
               output=digest(model),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               torch=t.__version__,history=hist)
    return model.eval(),stats
