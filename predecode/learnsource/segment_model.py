"""Language modelling from a causal in-context cache of both tokens and visible word pieces."""
from terminal import *
from segment_data import SEG
import gc,re

L=8
DELTA=.003
POWERS=(1.,.5,.625,.75,.875,1.125,1.25)
STRINGS=[TOK.id_to_token(i) for i in range(V)]
LEX=t.tensor([bool(re.fullmatch('Ġ?[A-Za-z]+',s)) for s in STRINGS])
PART=t.tensor([bool(re.fullmatch('[A-Za-z]+',s)) for s in STRINGS])
CAP=t.tensor([bool(re.match('Ġ?[A-Z]',s)) for s in STRINGS])
DIST=t.arange(T)[:,None]-t.arange(T)[None,:]
PRIOR=(DIST>0)[None]
PAIR=['bias','cos','same1','same2','same3','same4','recency','surprise_old','surprise_now',
      'continuation','capital','letters','length','closed','after_continuation','matched_continuation']
QUERY=['bias','entropy','pmax','maxcos','same1','same2','same3','p_history','p_continuation',
       'p_upper','previous_surprise','previous_continuation','previous_letter','age']

def peak():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)

def observed_probability(p,y):
    return p.gather(2,y[:,:,None]).squeeze(-1)

@t.no_grad()
def powprob(p,y,allpowers=True,extra=()):
    """Temperature grid, with all scalar reductions in float64. Slots absent at evaluation are NaN."""
    labels=observed_probability(p,y)
    grid=labels.new_full((*y.shape,len(POWERS)),float('nan'))
    grid[:,:,0]=labels
    if not allpowers and not any(extra):return grid
    root=p.sqrt()
    quarter=root.sqrt()
    eighth=quarter.sqrt()
    for i,fun in enumerate((lambda:root,lambda:root*eighth,lambda:root*quarter,
                             lambda:root*quarter*eighth,lambda:p*eighth,lambda:p*quarter),1):
        if allpowers or i in extra:
            z=fun()
            grid[:,:,i]=observed_probability(z,y)/z.sum(-1)
            del z
    return grid

def align_lengths(x,y):
    """Past suffixes and visible source lengths are inputs. Future LCP is scoring-only."""
    b,n=x.shape
    valid=PRIOR[:,:n,:n]
    dist=DIST[:n,:n].clamp_min(1)[None]
    suffix=(x[:,:,None]==x[:,None,:]).byte()
    pre=suffix
    post=(y[:,:,None]==y[:,None,:]).byte()
    lcp=post
    length=t.ones_like(y,dtype=t.uint8)
    active=LEX[y]
    for k in range(1,L):
        pre=F.pad(pre[:,:-1,:-1],(1,0,1,0))*(x[:,:,None]==x[:,None,:])
        suffix=suffix+pre
        post=F.pad(post[:,1:,1:],(0,1,0,1))*(y[:,:,None]==y[:,None,:])
        lcp=lcp+post
        if k>=n:continue
        active=active[:,:n-k]&PART[y[:,k:]]
        length[:,:n-k]+=active
    width=t.minimum(length[:,None,:],dist).byte()
    return suffix*valid,width*valid,lcp*valid

@t.no_grad()
def features(c,tokens,extra=None,dense=False):
    """Only 'src', 'query' and 'width' condition the model. Slots s >= t are always zero."""
    x,y=tokens[:,:-1],tokens[:,1:]
    n=x.shape[1]
    dist=DIST[:n,:n].clamp_min(1)[None]
    prior=PRIOR[:,:n,:n]
    hidden=c.before(x)
    h=c.m.last(c.block(hidden,c.m.cos,c.m.sin)[:,1:])
    logits=F.linear(h,c.m.embedding.weight)
    p=logits.double().softmax(-1)
    temp=powprob(p,y,extra is None,extra or ())
    lp=temp[:,:,0].log()
    assert t.isfinite(lp).all()
    # Source index s designates the key x[:s+1] and value x[s+1] = y[s].
    # Each row t may read such values only for s < t.
    a=F.normalize(h,dim=-1)
    similarity=(a@a.transpose(1,2))
    suffix,width,lcp=align_lengths(x,y)
    past=p.gather(2,y[:,None].expand(-1,n,-1))
    first=~((y[:,:,None]==y[:,None,:])&prior).any(-1)
    pmem=(past*first[:,None]*prior).sum(-1)
    old=(-lp[:,None,:]/8).clamp_max(3)
    current=(-past.log()/8).clamp_max(3)
    entry=[t.ones_like(similarity),2.5*(similarity-.5),suffix>=1,suffix>=2,suffix>=3,suffix>=4,
           -dist.log()/4,old,current,PART[y][:,None],CAP[y][:,None],LEX[y][:,None],
           (width.float()-1)/3,width<dist,PART[x][:,None],PART[y][:,None]&(suffix>=1)]
    src=t.stack([v.expand_as(similarity).half() for v in entry],-1)
    src.masked_fill_(~prior[:,:,:,None],0)
    top=similarity.masked_fill(~prior,-2.).amax(-1).clamp_min(0.)
    match=suffix.amax(-1)
    obs=F.pad((-lp[:,:-1]/8).clamp_max(3),(1,0))
    gat=[t.ones_like(top),-(p*p.log()).sum(-1)/4,p.amax(-1),top,match>=1,match>=2,match>=3,pmem,
         p[:,:,PART].sum(-1),p[:,:,CAP].sum(-1),obs,PART[x],LEX[x],t.arange(n)[None].expand_as(top)/T]
    query=t.stack([z.float() for z in gat],-1)
    assert src.shape[-1]==len(PAIR) and query.shape[-1]==len(QUERY)
    assert t.isfinite(query).all()
    # Invalid slots have zero width. The model never reads lcp, temp, y or the reporting strata.
    return dict(src=src,query=query,width=width,lcp=lcp,temp=temp,y=y,
                continuation=PART[y],previous=lcp.amax(-1)>0,**({'native':p} if dense else {}))

def material(c,part,n=None,extra=None):
    now=time.monotonic()
    path=CACHE/f'segment-{part}.npz'
    manifest='parallel.json' if part.startswith('parallel-') else ('speed-sources.json' if part.startswith('speed-') else 'material.json')
    assert sha(path)==json.loads((SEG/manifest).read_text())[part]['sha']
    data=load(f'segment-{part}',n)
    tokens=t.from_numpy(data['tokens']).long()
    bsz=6
    store={}
    for start in range(0,len(tokens),bsz):
        b=features(c,tokens[start:start+bsz],extra)
        for k,v in b.items():
            if k not in store:store[k]=t.empty((len(tokens),*v.shape[1:]),dtype=v.dtype)
            store[k][start:start+bsz]=v
        del b
        if (start+bsz)%300==0:
            print('windows',part,start+bsz,'seconds',round(time.monotonic()-now,2),'peak',peak(),flush=True)
    store['topic']=t.from_numpy(data['topic']).long()
    seconds=time.monotonic()-now
    print('material',c.seed,part,len(tokens),round(seconds,2),peak(),flush=True)
    return store,seconds

def visible_only(d):
    return {k:d[k] for k in ('src','query','width')}

class CacheMixture(nn.Module):
    """Tiny log-linear heads. The two-head single-token control matches parameter count."""
    def __init__(self,mode,initcos=20.,initgate=.15):
        super().__init__()
        self.mode=mode
        self.score=nn.Parameter(t.zeros(len(PAIR)))
        self.gate=nn.Parameter(t.zeros(len(QUERY)))
        with t.no_grad():
            self.score[1]=initcos/2.5
            self.gate[0]=math.log(initgate/(1-initgate))
        if mode in ('hybrid','dual'):
            self.choice=nn.Parameter(t.zeros(len(PAIR)))
            with t.no_grad():
                if mode=='dual':
                    self.choice[2:6]=t.tensor([2.,2.,2.,2.])
                    self.choice[6]=1.
                else:self.choice[0]=1.
        else:assert mode in ('token','span')
    def forward(self,src,query,width):
        h=src.to(self.score.dtype)
        query=query.to(self.score.dtype)
        q=(h@self.score).masked_fill(width==0,-1.e6).softmax(-1)
        if self.mode=='dual':
            q=.5*(q+(h@self.choice).masked_fill(width==0,-1.e6).softmax(-1))
        g=(query@self.gate).sigmoid().clamp(1.e-6,1.-1.e-6)*((width>0).any(-1))
        if self.mode=='hybrid':f=(h@self.choice).sigmoid()
        else:f=t.full_like(q,float(self.mode=='span'))
        return q,g,f

def double_policy(policy):
    q,g,f=policy
    q=q.double()
    return q/q.sum(-1,keepdim=True),g.double(),f.double()

def jumps(b,policy,background,truncate=False):
    """Complete jumps of size 1..L, plus each still compatible but unfinished span."""
    q,g,f=policy
    width=b['width'].long()
    lcp=b['lcp'].long()
    n=width.shape[1]
    mass=q*g[:,:,None]
    single=(1-g)*background+(mass*(1-f)*(lcp>0)).sum(-1)
    residue=mass*f
    if truncate:width=t.minimum(width,t.arange(n,0,-1)[None,:,None])
    jump=q.new_zeros((*g.shape,L+1)).scatter_add(-1,width,residue*(lcp>=width))
    jump=jump[:,:,1:]+F.pad(single[:,:,None],(0,L-1))
    if truncate:return jump,None
    last=t.minimum(lcp,(width-1).clamp_min(0))
    tail=q.new_zeros((*g.shape,L+1)).scatter_add(-1,last,residue)[:,:,1:]
    pending=tail.flip(-1).cumsum(-1).flip(-1)
    return jump,pending

def train_nll(b,policy,background):
    """Backward marginalisation over completed paths, censoring a jump at the horizon."""
    j,_=jumps(b,policy,background,truncate=True)
    bsz,n,_=j.shape
    lj=j.double().masked_fill(j<=0,1.).log().masked_fill(j<=0,-t.inf)
    backward=[j.new_zeros(bsz)]
    for i in range(n-1,-1,-1):
        nterms=min(n-i,L)
        tail=t.stack(backward[-nterms:][::-1],-1)
        backward.append((lj[:,i,:nterms]+tail).logsumexp(-1))
    return -backward[-1]/n

def logaddfluence(logentry,kernel,tick):
    count=min(tick,L)
    starts=t.arange(tick-count,tick)
    sizes=t.arange(count-1,-1,-1)
    src=t.stack(logentry[-count:],-1)
    return (src+kernel[:,starts,sizes]).logsumexp(-1)

@t.no_grad()
def forward_paths(base,jump,pending,delta=None):
    """Probability of every prefix. delta=None means an unprotected cache model."""
    assert jump.dtype==t.float64
    bsz,n,_=jump.shape
    active=delta is not None
    if active:
        inactive=F.pad((base.log()-delta).cumsum(-1),(1,0))
        hazard=math.log(-math.expm1(-delta))
    lj,lt=jump.log(),pending.log()
    entry=[base.new_full((bsz,),hazard if active else 0.)]
    logs=[base.new_zeros(bsz)]
    for tick in range(1,n+1):
        completed=logaddfluence(entry,lj,tick)
        openmass=logaddfluence(entry,lt,tick)
        likelihood=t.logaddexp(completed,openmass)
        if active:
            likelihood=t.logaddexp(inactive[:,tick],likelihood)
            completed=t.logaddexp(inactive[:,tick]+hazard,completed)
        entry.append(completed)
        logs.append(likelihood)
    out=t.stack(logs,-1)
    assert t.isfinite(out).all() and (out.diff(dim=-1)<=1e-10).all()
    if active:assert (out-inactive>=-1.e-9).all()
    return out

@t.no_grad()
def one_token_paths(base,q,g,lcp,background):
    # Sum over the time of the only possible model switch, without a Python scan.
    prob=(1.-g)*background+g*(q*(lcp>0)).sum(-1)
    free=F.pad(prob.log().cumsum(1),(1,0))
    inactive=F.pad((base.log()-DELTA).cumsum(1),(1,0))
    switched=(inactive[:,:-1]-free[:,:-1]).logcumsumexp(1)+math.log(-math.expm1(-DELTA))
    safe=t.logaddexp(inactive,free+F.pad(switched,(1,0),value=-t.inf))
    assert t.isfinite(safe).all() and (safe.diff(dim=-1)<=1.e-10).all()
    assert (safe>=inactive-1.e-9).all()
    return free,safe

@t.no_grad()
def score_paths(b,policy,background):
    base=b['temp'][:,:,0]
    q,g,f=double_policy(policy)
    if not f.any():return one_token_paths(base,q,g,b['lcp'],background)
    j,h=jumps(b,(q,g,f),background)
    free=forward_paths(base,j,h)
    safe=forward_paths(base,j,h,DELTA)
    return free,safe

def policies_fixed(b,kind,rate,scale):
    prior=b['width']>0
    z=b['src'].float()
    if kind=='cos':scores=z[:,:,:,1]*(scale/2.5)
    elif kind=='recency':scores=z[:,:,:,6]*scale
    elif kind=='suffix':scores=z[:,:,:,2:6].sum(-1)*scale
    elif kind=='none':scores=z[:,:,:,0]*0
    else:raise ValueError(kind)
    q=scores.masked_fill(~prior,-1.e6).softmax(-1)
    return q,rate*prior.any(-1),t.zeros_like(q)

class ResidualCache(CacheMixture):
    """Stronger controls with two shared nonlinear logits and a nonlinear gate."""
    def __init__(self,mode):
        assert mode in ('dual','hybrid')
        super().__init__(mode)
        self.r_pair=nn.Sequential(nn.Linear(len(PAIR),8),nn.SiLU(),nn.Linear(8,2))
        self.r_gate=nn.Sequential(nn.Linear(len(QUERY),8),nn.SiLU(),nn.Linear(8,1))
        for layer in (self.r_pair[-1],self.r_gate[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
    def forward(self,src,query,width):
        h=src.float()
        a,b=self.r_pair(h).unbind(-1)
        q=(h@self.score+a).masked_fill(width==0,-1.e6).softmax(-1)
        extra=h@self.choice+b
        if self.mode=='dual':
            q=.5*(q+extra.masked_fill(width==0,-1.e6).softmax(-1))
            f=t.zeros_like(q)
        else:f=extra.sigmoid()
        g=(query@self.gate+self.r_gate(query).squeeze(-1)).sigmoid().clamp(1.e-6,1.-1.e-6)
        return q,g*(width>0).any(-1),f
