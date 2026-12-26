"""Protect all non-donor probabilities pointwise while learning an unrestricted source pointer."""
from terminal_eval import *

@dataclass(frozen=True)
class Mix:
    kind:str
    cap:float=.85
    source:float=0.
    n:int=128
    exposures:int=512
    batch:int=16
    lr:float=.0025
    def key(self):
        return f'{self.kind}-{round(self.cap*100)}-{round(self.source*100)}-{self.n}-{self.exposures}'

def donors(data):
    # Fixed from the small training set across sample budgets. The answer labels of the
    # development/test groups play no role, and no held-out alias is in D.
    selected=t.cat([data['label'][:128],data['alt'][:128]]).unique()
    assert not set(selected.tolist())&HELD
    d=t.zeros(V,dtype=t.bool)
    d[selected]=True
    return d

def frozen(c,x,idx,precise=False,h=None):
    # No gradients for the base; use ordinary detached tensors for the pointer optimizer.
    with t.no_grad():
        if h is None:h=c.before(x)
        norm=c.block.ln1(h[:,1:])
        out=c.block(h,c.m.cos,c.m.sin)
        post=c.m.last(takeh(out,idx+1))
        logits=F.linear(post,c.m.embedding.weight)
        z=logits.logsumexp(-1)
        p=(logits.double() if precise else logits).softmax(-1)
        return norm,post,z,p

def prepare_cache(c,data,d,preloaded=None):
    cache={}
    start=time.monotonic()
    for part in ('x','alias'):
        rows=[]
        for i in range(0,len(data['x']),12):
            b=take(data,slice(i,i+12))
            x=b[part]
            q=b['len']-1
            g=t.Generator().manual_seed(9617+i)
            samples=((t.arange(8)[None]+t.rand(len(x),1,generator=g))*q[:,None]/8).long()
            idx=t.cat([q[:,None],samples],1)
            y=t.cat([takeh(x,b['src'])[:,None],x.gather(1,samples+1)],1)
            pre=None if preloaded is None else preloaded[part][i:i+len(x)]
            k,h,z,p=frozen(c,x,idx,h=pre)
            rows.append(dict(x=x,k=k,h=h,z=z,prob=p.gather(2,y[:,:,None]).squeeze(2),
                        mass=p[:,:,d].sum(-1),fake_mass=p[:,:,d.roll(731)].sum(-1),donor=d[y],
                        fake_donor=d.roll(731)[y],idx=idx,y=y,src=b['src'],dst=b['dst']))
        cache[part]={key:t.cat([r[key] for r in rows]) for key in rows[0]}
        del rows
        print('cache',part,len(data['x']),round(time.monotonic()-start,1),
              round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),'MiB',flush=True)
    return cache

class Pointer(nn.Module):
    def __init__(self,a,seed,center):
        super().__init__()
        self.plan=a
        self.center=center
        t.manual_seed(seed)
        self.q=nn.Linear(192,64,bias=False)
        self.k=nn.Linear(192,64,bias=False)
        self.g=nn.Linear(192,1,bias=False)
        self.sink=nn.Parameter(t.zeros(64))
        for layer in (self.q,self.k,self.g):nn.init.normal_(layer.weight,0.,.02)
    def forward(self,k,h,z,idx):
        a=self.plan
        q=self.q(h)
        score=q@self.k(k).transpose(1,2)/8.
        score=score.masked_fill(t.arange(k.shape[1])[None,None,:]>idx[:,:,None],-t.inf)
        null=(q@self.sink/8.).unsqueeze(-1)
        dist=t.cat([score,null],dim=-1).softmax(-1)
        g=self.g(h).squeeze(-1)
        if a.kind=='raw':g=g-z
        elif a.kind=='center':g=g-z+self.center-1
        else:g=g-1
        gate=a.cap*t.sigmoid(g)
        return dist,gate,score

def factors(kind,gate,dist,mass):
    # Use the same gate and fallback probability for all versions.
    effective=gate*(1-dist[:,:,-1])
    if kind in ('target','uniform','fake'):return effective,gate*mass
    return effective,gate
def pointer_loss(m,b):
    a=m.plan
    dist,g,score=m(b['k'],b['h'],b['z'],b['idx'])
    good=(b['x'][:,None,:]==b['y'][:,:,None])
    copy=(dist[:,:,:-1]*good).sum(-1)
    mass=b['fake_mass'] if a.kind=='fake' else b['mass']
    penalty,bonus=factors(a.kind,g,dist,mass)
    if a.kind in ('target','fake'):
        penalty=penalty*(b['fake_donor'] if a.kind=='fake' else b['donor'])
    elif a.kind=='uniform':penalty=penalty*mass
    prob=(1-penalty)*b['prob']+bonus*copy
    ce=-t.log(prob.clamp_min(1e-30))
    aux=F.cross_entropy(score[:,0],b['src'] if a.source>=0 else b['dst'])
    obj=ce.mean()+abs(a.source)*aux
    return obj,[float(v.detach()) for v in (ce[:,0].mean(),ce.mean(),g[:,0].mean(),aux)]

def train_pointer(c,cache,a):
    center=float(t.cat([cache[k]['z'][:128,0] for k in cache]).mean())
    m=Pointer(a,c.seed,center)
    rng=np.random.default_rng(c.seed+3191)
    ix=np.concatenate([rng.permutation(a.n) for _ in range(math.ceil(a.exposures/a.n))])[:a.exposures]
    seq=ix.reshape(-1,a.batch)
    opt=t.optim.AdamW(m.parameters(),lr=a.lr,betas=(.9,.95),weight_decay=.01)
    hist=[]
    t0=time.monotonic()
    for j,index in enumerate(seq):
        b={k:t.cat([cache[p][k][index] for p in cache]) for k in cache['x']}
        warm=max(2,len(seq)//20)
        frac=max(0,(j-warm)/(max(1,len(seq)-warm)))
        lr=a.lr*min(1.,(j+1)/warm)*(.1+.45*(1+math.cos(math.pi*frac)))
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        loss,stats=pointer_loss(m,b)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        hist.append([j+1,lr,*stats,float(grad),time.monotonic()-t0])
    summary=dict(seed=c.seed,model=c.base.base_digest,order_hash=rowhash(ix),plan=asdict(a),
            parameters=sum(p.numel() for p in m.parameters()),center=center,output=digest(m),
            time=time.monotonic()-t0,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            history=hist)
    print('pointer',a.key(),'gate',round(hist[-1][4],4),'time',round(summary['time'],3),flush=True)
    return m.eval(),summary

def mixture(p,x,donor,kind,dist,g):
    if kind=='fake':donor=donor.roll(731)
    if p.dtype==t.float64:
        # Normalize the comparatively short position distribution in the same precision as P.
        dist=dist.double()
        dist=dist/dist.sum(-1,keepdim=True)
        g=g.double()
    mass=p[:,:,donor].sum(-1)
    penalty,bonus=factors(kind,g,dist,mass)
    if kind in ('target','fake'):
        updated=p.clone()
        updated[:,:,donor]*=(1-penalty[:,:,None])
    elif kind=='uniform':
        updated=p*(1-penalty*mass)[:,:,None]
    else:updated=p*(1-penalty[:,:,None])
    result=updated.scatter_add(2,x[:,None].expand(-1,p.shape[1],-1),bonus[:,:,None]*dist[:,:,:-1])
    assert (result.sum(-1)-1.).abs().max()<(1e-12 if p.dtype==t.float64 else 1e-5)
    if kind=='target':assert (result[:,:,~donor]>=p[:,:,~donor]).all()
    return result,penalty,bonus
def prepare_models(c,arms,folder):
    folder.mkdir(exist_ok=True,parents=True)
    data=training(max(a.n for a in arms),c.seed)
    donor=donors(data)
    write_json(folder/'donors.json',dict(ids=t.where(donor)[0].tolist(),terms=[TOK.id_to_token(int(v)) for v in t.where(donor)[0]]))
    cache=prepare_cache(c,data,donor)
    models={}
    for a in arms:
        key=a.key()
        m,stats=train_pointer(c,cache,a)
        models[key]=(m,a.kind)
        if a.kind=='target' and a.source==0:
            models[key+'-useUniform']=(m,'uniform')
            models[key+'-useGlobal']=(m,'global')
        write_json(folder/(key+'.json'),stats)
    return models,donor

@t.inference_mode()
def measure_mass(c,models,donor,part,folder,alias=False,collector=None):
    guard=part.startswith('guard')
    d=tensorize(load(part))
    logs=defaultdict(list)
    t0=time.monotonic()
    for start,b in slices(d,5 if guard else 12):
        x=b['alias' if alias else 'x']
        label=b['alt' if alias else 'label']
        idx=t.arange(x.shape[1])[None].expand_as(x) if guard else (b['len']-1)[:,None]
        y=t.cat([x[:,1:],label[:,None]],1) if guard else label[:,None]
        k,h,z,p=frozen(c,x,idx,precise=True)
        base=p.gather(2,y[:,:,None]).squeeze(2)
        for name,(m,kind) in [( 'base',(None,None)),*models.items()]:
            if m is None:
                new,gate,loss,total=p,t.zeros_like(z),t.zeros_like(z),t.zeros_like(z)
            else:
                dist,gate,_=m(k,h,z,idx)
                if collector is not None and '-use' not in name:
                    collector(name,m,p,x,y,dist,gate,z,guard)
                new,loss,total=mixture(p,x,donor,kind,dist,gate)
            if guard:
                prob=new.gather(2,y[:,:,None]).squeeze(2)
                fg=donor[y]
                pred=new.argmax(-1)
                known=t.tensor(sorted(ALL))
                errors=t.isin(pred,known)&~t.isin(y,known)
                diff=base.log()-prob.log()
                if kind=='target':
                    assert diff[~fg].max()<=1e-6 and diff.max()<=-math.log1p(-m.plan.cap)+1e-5
                r=dict(doc=b['doc'],nll=-prob.log().mean(1),correct=(pred==y).float().mean(1),
                       false_n=errors.sum(1),nonname_n=(~t.isin(y,known)).sum(1),rate=fg.float().mean(1),
                       extra=(diff*~fg).mean(1),inside=(diff*fg).mean(1),broken=((diff>1e-6)&~fg).float().mean(1),
                       max_cost=diff.max(1).values,gate=gate.mean(1))
            else:
                r=target_table(new[:,0].clamp_min(1e-30).log(),b,x,label)
                r.update(gate=gate[:,0],penalty=loss[:,0],bonus=total[:,0],available=p[:,0,donor].sum(-1))
            logs[name].append(r)
    results={}
    tag=part+('' if guard else '-alias' if alias else '-clean')
    for name,rows in logs.items():
        tab=join(rows)
        np.savez_compressed(folder/f'{name}-{tag}.npz',**tab)
        s=summary(tab)
        for k in ('rate','inside','extra','broken','gate','penalty','bonus','available'):
            if k in tab:s[k]=float(np.mean(tab[k]))
        results[name]=s
        print(tag,name,*[round(s[k],5) for k in ('correct','nll','pair','gate','extra','broken') if k in s],flush=True)
    write_json(folder/f'summary-{tag}.json',results)
    print('elapsed',tag,round(time.monotonic()-t0,2),flush=True)
    return results

if __name__=='__main__':
    folder=Path('mass-dev')
    c=Core(21713)
    arms=[Mix('raw',1.),Mix('center',1.),Mix('global',1.),Mix('fake')]+[
        Mix(kind,cap) for cap in (.85,.95) for kind in ('target','uniform','global')]+[
        Mix(kind,.85,s) for s in (.1,-.1) for kind in ('global','target')]
    models,donor=prepare_models(c,arms,folder)
    for which,alias in [('dev',True),('dev',False),('guard_dev',False)]:measure_mass(c,models,donor,which,folder,alias)
