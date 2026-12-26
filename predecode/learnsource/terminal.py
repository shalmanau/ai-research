"""One untied final query/output projection. Prefix states can be shared exactly across arms."""
from measure import *
import copy
from dataclasses import replace

@dataclass(frozen=True)
class Arm:
    kind:str
    n:int=128
    exposures:int=1280
    batch:int=16
    lr:float=.0025
    strength:float=.5
    retain:int=8
    trial:str=''
    def key(self):
        return f'{self.kind}{self.trial}-{self.n}-{self.exposures}'
    @property
    def pairs(self):
        if self.kind in ('jac','noise','wrong','inv'): return ('plus','minus')
        if self.kind in ('base','clean'):return ('x',)
        return ('x','alias')

class Core:
    def __init__(self,seed):
        self.seed=seed
        self.base=Model(Plan(arm='base',seed=seed)).eval().requires_grad_(False)
        self.m=self.base.m
        self.block=self.m.blocks[1]
    @t.no_grad()
    def before(self,x,pert=None):
        h=self.m.enter(x)
        if pert is not None:h=h+F.pad(pert*self.base.in_scale,(0,0,1,0))
        for _ in range(3):h=self.m.advance(h)
        return self.m.blocks[0](h,self.m.cos,self.m.sin)
    @t.no_grad()
    def precompute(self,b,which,n):
        t0=time.monotonic()
        h=t.zeros(n,T+1,192)
        order=t.argsort(b['len'][:n],stable=True) if which in ('x','alias') else None
        for start in range(0,n,12):
            sl=slice(start,min(n,start+12))
            if order is not None:
                # The causal mask rules out all trailing padding from every supervised query.
                ix=order[sl]
                width=int(b['len'][ix].max())
                h[ix,:width+1]=self.before(b[which][ix,:width])
                continue
            x=b[which if which in ('x','alias') else 'x'][sl]
            pert=None
            if which in ['plus','minus']:
                r=signal(self.seed+47771+start,x)*b['mask'][sl].unsqueeze(-1)
                pert=(.1 if which=='plus' else -.1)*r
            h[sl]=self.before(x,pert)
        print('features',self.seed,which,n,round(time.monotonic()-t0,2),'s',flush=True)
        return h

def training(n,seed):
    d=load('train',n)
    for i,(x,mask,doc) in enumerate(zip(d['x'],d['mask'],d['doc'])):
        rng=np.random.default_rng(seed+int(doc)+1514)
        p=np.flatnonzero(mask)
        # Disjoint old/new names isolate both sources' responses.
        supply=[list(rng.permutation([u for u in group if u not in x])) for group in NAMES['train']]
        for j in p:d['alias'][i,j]=supply[GENDER[x[j]]].pop()
        d['alt'][i]=d['alias'][i,d['src'][i]]
        assert len(set(x[p])|set(d['alias'][i,p]))==4
    return tensorize(d)

class Last(nn.Module):
    def __init__(self,core,arm):
        super().__init__()
        self.core=core
        self.arm=arm
        b=core.block
        self.q=nn.Parameter(b.qkv.weight[:192].detach().clone())
        self.o=nn.Parameter(b.proj.weight.detach().clone())
        if arm.kind in ('pointer','pointmix'):
            t.manual_seed(core.seed)
            self.cp=nn.ModuleDict(dict(q=nn.Linear(192,64,bias=False),k=nn.Linear(192,64,bias=False),
                                       gate=nn.Linear(192,1,bias=False)))
            self.sink=nn.Parameter(t.zeros(64))
            for p in self.cp.parameters():nn.init.normal_(p,0.,.02)
    def forward(self,h,x,idx):
        # idx is zero-based among text tokens. h also has the learned prefix at index 0.
        c=self.core
        b=c.block
        B,L,D=h.shape
        Q=idx.shape[1]
        z=b.ln1(h)
        inp=takeh(z,idx+1)
        q=F.linear(inp,self.q).reshape(B,Q,3,64).transpose(1,2)
        kv=F.linear(z,b.qkv.weight[192:]).reshape(B,L,2,3,64).transpose(1,3)
        k,v=kv.unbind(2)
        cc,ss=c.m.cos,c.m.sin
        q=rotate(q,cc[idx+1][:,None],ss[idx+1][:,None])
        k=rotate(k,cc[:L],ss[:L])
        s=q@k.transpose(-1,-2)/8.
        s=s.masked_fill(t.arange(L)[None,None,None,:]>(idx+1)[:,None,:,None],-t.inf)
        att=s.softmax(-1)
        out=(att@v).transpose(1,2).reshape(B,Q,D)
        a=takeh(h,idx+1)+F.linear(out,self.o)
        g,u=b.up(b.ln2(a)).chunk(2,-1)
        y=a+b.down(F.silu(g)*u)
        post=c.m.last(y)
        logits=F.linear(post,c.m.embedding.weight)
        if self.arm.kind not in ('pointer','pointmix'):
            return logits.log_softmax(-1),y,s
        # A CP-style contextual pointer with 64-dimensional keys on pre-last normalized states.
        # Compare as an alternative architecture, not as the exact CPLM implementation.
        pq=self.cp['q'](post)
        pk=self.cp['k'](z[:,1:])
        sc=pq@pk.transpose(-1,-2)/8.
        sc=sc.masked_fill(t.arange(x.shape[1])[None,None,:]>idx[:,:,None],-t.inf)
        null=(pq@self.sink/8.).unsqueeze(-1)
        dist=t.cat([sc,null],dim=-1).softmax(-1)
        gate=t.sigmoid(self.cp['gate'](post)-(logits.logsumexp(-1,keepdim=True) if self.arm.kind=='pointer' else 1.))
        vocab=logits.softmax(-1)*(1-gate*(1-dist[:,:,-1:]))
        lp=vocab.scatter_add(-1,x[:,None].expand(-1,Q,-1),gate*dist[:,:,:-1]).clamp_min(1e-30).log()
        return lp,y,s

def teach(last,cache,data,step,ix):
    core=last.core
    a=last.arm
    B=len(ix)
    b=take(data,ix)
    query=b['len']-1
    g=t.Generator().manual_seed(core.seed+704353+step)
    extras=((t.arange(a.retain)[None]+t.rand(B,1,generator=g))*query[:,None]/max(1,a.retain)).long()
    idx=t.cat([query[:,None],extras],1)
    view=a.pairs
    h=t.cat([cache[k][ix] for k in view])
    x=t.cat([b['alias' if k=='alias' else 'x'] for k in view])
    idx=idx.repeat(len(view),1)
    src=b['src'].repeat(len(view))
    dst=b['dst'].repeat(len(view))
    y=takeh(x,src)
    other=takeh(x,dst)
    target=t.cat([y[:,None],x.gather(1,idx[:,1:]+1)],1)
    lp,hidden,s=last(h,x,idx)
    ce=-lp.gather(2,target[:,:,None]).squeeze(2)
    aux=t.tensor(0.)
    if a.kind=='attn':
        aux=F.cross_entropy(s[:,0,0,:],src+1)
    if a.kind=='choice':
        aux=F.softplus(takeh(lp[:,0],other)-takeh(lp[:,0],y)).mean()
    if a.kind=='retain':
        # Stronger CE on the supervised last word, independent of any copying mechanism.
        aux=ce[:,0].mean()
    if a.kind in ('jac','wrong','inv'):
        mark='tag_dst' if a.kind=='wrong' else 'tag_src'
        if mark not in cache:
            raw=[]
            for start in range(0,len(cache['plus']),12):
                sl=slice(start,min(len(cache['plus']),start+12))
                rand=signal(core.seed+47771+start,data['x'][sl])
                pick=data['dst' if a.kind=='wrong' else 'src'][sl]
                raw.append(takeh(rand,pick))
            cache[mark]=t.cat(raw)
        tags=cache[mark][ix]
        u,v=hidden[:,0].chunk(2)
        diff=(u-v)/(.2*core.base.out_scale)
        aux=(diff-(0. if a.kind=='inv' else .5)*tags).square().mean()
    if a.kind in ('finite','finite_wrong'):
        i=other if a.kind=='finite_wrong' else y
        basis=core.m.embedding(i)/core.base.in_scale
        expected=.5*(basis[B:]-basis[:B])
        delta=(hidden[B:,0]-hidden[:B,0])/core.base.out_scale
        aux=(delta-expected).square().mean()
    if a.kind in ('contrast','opposite','mass'):
        delta=lp[B:,0]-lp[:B,0]
        effects=[]
        for token in (y,other):
            effects.append(.5*(takeh(delta,token[B:])-takeh(delta,token[:B])))
        if a.kind=='mass':
            aux=F.softplus(1.-(effects[0]+effects[1])*.5).mean()
        else:
            sign=-1. if a.kind=='opposite' else 1.
            aux=F.softplus(sign*(effects[1]-effects[0])).mean()
    return ce.mean()+a.strength*aux,[float(ce[:,0].mean().detach()),float(ce.mean().detach()),float(aux.detach())]

def learn(core,cache,data,a):
    last=Last(core,a)
    if a.kind=='base':return last,{}
    opt=t.optim.AdamW(last.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
    assert a.exposures%a.batch==0
    rng=np.random.default_rng(core.seed+3191)
    order=np.concatenate([rng.permutation(a.n) for _ in range(math.ceil(a.exposures/a.n))])[:a.exposures]
    seq=order.reshape(-1,a.batch)
    hist=[]
    t0=time.monotonic()
    t_cpu=time.process_time()
    for j,ix in enumerate(seq):
        warm=max(2,len(seq)//20)
        frac=max(0,(j-warm)/(max(1,len(seq)-warm)))
        lr=a.lr*min(1.,(j+1)/warm)*(.1+.45*(1+math.cos(math.pi*frac)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,stats=teach(last,cache,data,j,ix)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(last.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        hist.append([j+1,lr,*stats,float(grad),time.monotonic()-t0])
    stats=dict(arm=asdict(a),order_hash=rowhash(order),seed=core.seed,source=core.base.base_digest,
               cpu=time.process_time()-t_cpu,seconds=time.monotonic()-t0,
               trainable=sum(p.numel() for p in last.parameters() if p.requires_grad),
               input_views=len(a.pairs)*a.exposures,unique_views=len(a.pairs)*a.n,output=digest(last),
               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,history=hist,torch=t.__version__)
    print('fit',core.seed,a.key(),round(stats['seconds'],2),'s',round(stats['peak_mib']),'MiB',flush=True)
    return last.eval(),stats
