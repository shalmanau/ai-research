"""Prefix-by-prefix replay for safe adaptation. Only visible features go to the rule."""
from confirm import *
import re

SMALL=('global','global85','direct','center','raw')
BIG=('large','largeDirect','largeCenter')
SHORT=('short-direct','short-global','short-center','short-raw')
ALL_ARMS=SMALL+BIG
REPLAY=HERE/'reserve'
REPLAY.mkdir(exist_ok=True)
MARK=t.tensor([bool(re.fullmatch('Ġ[A-Z][a-z]+',TOK.id_to_token(i))) for i in range(V)])

@t.no_grad()
def invent(c,d):
    """Build ordinary word sets from training only. An uppercase initial is not an entity label."""
    data=load('train',128)
    count=t.tensor(np.bincount(data['x'][data['mask']],minlength=V))
    top=t.argsort(count,descending=True,stable=True)[:8]
    assert (count[top]>0).all()
    emb=F.normalize(c.m.embedding.weight,dim=-1)
    near=emb@F.normalize(emb[top].mean(0),dim=-1)
    strict=MARK.clone()
    strict[top]=False
    widths=min(64,int(strict.sum()))
    similar=t.argsort(near.masked_fill(~strict,-t.inf),descending=True,stable=True)[:widths]
    normal=np.flatnonzero([bool(re.fullmatch('Ġ[a-z]{2,}',TOK.id_to_token(i))) for i in range(V)])
    placebo=t.tensor(np.random.default_rng(c.seed+4099).permutation(normal)[:widths])
    groups=dict(title=t.where(MARK)[0],other=t.where(MARK&~d)[0],
                near=similar,random=placebo)
    tr=training(128,c.seed)
    used=t.zeros(V,dtype=t.bool)
    used[t.cat([tr['x'].flatten(),tr['alias'].flatten()])]=True
    unknown=MARK&~used
    groups['unread']=t.where(unknown)[0]
    groups['reserved']=t.where(unknown|(d&strict))[0]
    for k in ('title','other','unread','reserved'):
        groups['placebo'+k]=t.tensor(np.random.default_rng(c.seed+4099).permutation(normal)[:len(groups[k])])
    assert all(len(v)>0 for v in groups.values())
    write_json(REPLAY/f'smoothing-{c.seed}.json',dict(frequent=top.tolist(),sizes={k:len(v) for k,v in groups.items()},
                     groups={k:v.tolist() for k,v in groups.items()}))
    return groups

def restored(seed,arms):
    heads,terms,_=final_arms()
    loc=Path('confirmation')/f'source-{seed}'
    c=Core(seed)
    pp,tm,d=restore_models(c,heads,terms,loc)
    if set(arms)&set(SHORT):additional(c,pp,d,loc)
    c.groups=invent(c,d)
    return c,{k:pp[k] for k in arms},d

def cases(part,seed):
    if part=='train-pair':
        d=training(128,seed)
        d={k:v.numpy() for k,v in d.items()}
        return {k:np.concatenate([d[k],d[{'x':'alias','label':'alt'}.get(k,k)]]) for k in d}
    if part.startswith('fresh-'):
        d=take(load('train'),slice(1280,2304))
        assert np.all((d['src']<d['dst'])==(np.arange(1024)%2==0))
        if part=='fresh-alias':
            for j,(x,mask,doc) in enumerate(zip(d['x'],d['mask'],d['doc'])):
                alt,table=renaming(x,np.flatnonzero(mask),'test',919073+int(doc))
                d['x'][j]=alt
                d['label'][j]=table[int(d['label'][j])]
        else:assert part=='fresh-clean'
        return d
    if part.startswith('dev-'):
        d=load('dev')
        if part=='dev-alias':d.update(x=d['alias'],label=d['alt'])
        else:assert part=='dev-clean'
        return d
    if part in ('guard_dev','freshguard','wikipedia'):return load(part)
    if part.startswith('books-'):return book_windows(part[6:])
    raise ValueError(part)

def book_windows(mode):
    # Existing 96-token raw left windows. No options or answer text participate in recoding.
    if mode=='original':
        items=[r for r in json.loads((CACHE/'cbt_cases.json').read_text()) if r['kind']=='original']
    else:items=json.loads((CACHE/f'cbt-{mode}.json').read_text())
    out=dict(x=np.zeros((len(items),T),np.int16))
    for k in ('doc','book','len','label','recoded'):
        out[k]=np.zeros(len(items),np.int32)
    for i,r in enumerate(items):
        assert len(r['x'])<=T
        out['x'][i,:len(r['x'])]=r['x']
        out['doc'][i],out['book'][i]=r['doc'],r['book']
        out['len'][i],out['label'][i]=len(r['x']),r['y'][0]
        out['recoded'][i]=r.get('recoded',0)
    return out

@t.inference_mode()
def extract_batch(c,pp,d,x,y,verify=False):
    """Scores sufficient for any conventional soft mixture and any single-address decision."""
    n,w=x.shape
    idx=t.arange(w)[None].expand_as(x)
    k,h,z,p=frozen(c,x,idx,precise=True)
    py=p.gather(2,y[:,:,None]).squeeze(2)
    top,win=p.max(2)
    mass=p[:,:,d].sum(2)
    pos=t.arange(w)[None,None,:]
    first=(x[:,:,None]==x[:,None,:]).long().argmax(-1)
    support=x[:,None,:].expand(n,w,w)
    p_sup=p.gather(2,support)
    seen=support==y[:,:,None]
    common=dict(pmax=top,win=win,mass=mass,p_true=py,true=y,
        entropy=-(p*p.clamp_min(1.e-40).log()).sum(2),
        rootnorm=p.sqrt().sum(2),repeat_true=(seen&(pos<=idx[:,:,None])).any(2)&MARK[y])
    for key,ids in c.groups.items():
        subset=p[:,:,ids]
        best,imax=subset.max(2)
        membership=t.zeros(V,dtype=t.bool);membership[ids]=True
        common[key+'_pick']=ids[imax]
        common[key+'_delta']=len(ids)*(top-best)
        common[key+'_mass']=subset.sum(2)
        common[key+'_true']=membership[y].double()/len(ids)
    ans={}
    for key,head in pp.items():
        dist,gate,_=head(k,h,z,idx)
        slots=dist[:,:,:-1].double()
        real=slots.sum(2)
        assert (real>0).all()
        weights=slots/real[:,:,None]
        g=gate.double()*real/dist.double().sum(2)
        accum=t.zeros_like(weights).scatter_add_(2,first[:,None].expand_as(weights),weights)
        vals,which=accum.topk(2,-1)
        candidate=x.gather(1,which[:,:,0])
        base=p.gather(2,candidate[:,:,None]).squeeze(2)
        same=support==candidate[:,:,None]
        before=(pos<=idx[:,:,None])
        count=(same&before).sum(2)
        gap=idx-t.where(same&before,pos,-1).amax(2)
        assert (count>=1).all() and (gap>=0).all()
        qy=(weights*seen).sum(2)
        # For a soft mixture, each word gives an affine inequality in the copy proportion.
        # Extra unboosted copies of a candidate and the old winner are weakly dominated.
        a=(qy-py)[:,:,None]-t.cat([accum-p_sup,-top[:,:,None]],-1)
        b=t.cat([p_sup,top[:,:,None]],-1)-py[:,:,None]
        # Ensure an exact zero for the row of the candidate itself, independent of sum order.
        owner=t.cat([seen&(accum>0),t.zeros_like(y,dtype=t.bool)[:,:,None]],-1)
        a[owner]=0.
        lo=t.where(a>0,b/a,-t.inf).amax(2)
        hi=t.where(a<0,b/a,t.inf).amin(2)
        lo[((a==0)&(b>0)).any(2)]=t.inf
        fields=dict(cand=candidate,pc=base,point=vals[:,:,0],second=vals[:,:,1],
                    mark=MARK[candidate],gap=gap,count=count,g=g,gate=gate.double(),
                    usable=real/dist.double().sum(2),
                    q_true=qy,lo_true=lo,hi_true=hi)
        if verify:
            full=t.zeros_like(p).scatter_add_(2,support,weights)
            assert t.allclose(full.amax(2),fields['point'],atol=1.e-12,rtol=0.)
            assert t.allclose(full.gather(2,candidate[:,:,None]).squeeze(2),fields['point'],atol=1.e-12,rtol=0.)
            for alpha in (g, .05+.45*mass, .2+.2*real):
                pred=(p+alpha[:,:,None]*(full-p)).argmax(2)
                assert t.equal((alpha>=lo)&(alpha<=hi),pred==y),(key,float(((pred==y)!=((alpha>=lo)&(alpha<=hi))).sum()))
        ans[key]=fields
    return common,ans

def concatenate(rows):
    out={}
    for k in rows[0]:
        parts=[r[k] for r in rows]
        if isinstance(parts[0],dict):out[k]=concatenate(parts)
        else:
            a=t.cat(parts).numpy()
            if a.dtype==np.int64:a=a.astype('int32' if k in ('doc','location') else 'int16')
            out[k]=a
    return out

def replay(network,part,verify=False,group=5):
    c,pp,d=network
    data=cases(part,c.seed)
    rows=[]
    tic=time.monotonic()
    for start in range(0,len(data['x']),group):
        b=tensorize(take(data,slice(start,start+group)))
        x=b['x']
        y=t.cat([x[:,1:],t.zeros_like(x[:,:1])],1)
        y.scatter_(1,(b['len']-1)[:,None],b['label'][:,None])
        public,per=extract_batch(c,pp,d,x,y,verify and start==0)
        rows.append(dict(doc=b['doc'],length=b['len'],shared=public,arms=per))
    r=concatenate(rows)
    print('replay',c.seed,part,len(data['x']),len(pp),round(time.monotonic()-tic,2),
         'peak MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)
    return r

def preflight(net):
    # Prefix scores may be calculated in one teacher-forced pass because both attention
    # mechanisms are causal. Change every later token, including gold labels, to test this.
    c,pp,d=net
    x=tensorize(load('train',2))['x'][:,:38]
    y=x.roll(-1,1)
    x2=x.clone();x2[:,20:]=t.arange(1,19)[None,:]
    a,b=extract_batch(c,pp,d,x,y,True)
    h,j=extract_batch(c,pp,d,x2,t.zeros_like(y),True)
    largest=0.
    for u,v in [(a,h)]+[(b[k],j[k]) for k in b]:
        for key in u:
            if key.endswith('true'):continue
            val=float((u[key][:,:20].double()-v[key][:,:20].double()).abs().max())
            largest=max(largest,val)
    assert largest<1.e-9,largest
    print('prefix invariance and dense check passed',largest,flush=True)

def split_replay(d,k):
    all_fields={**d['shared'],**d['arms'][k]}
    observations={x:v for x,v in all_fields.items() if not x.endswith('true')}
    labels={x:v for x,v in all_fields.items() if x.endswith('true')}
    assert {'true','p_true','q_true','lo_true','hi_true'}<=set(labels)
    return observations,labels
