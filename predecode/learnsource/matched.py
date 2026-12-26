"""Additional equal-cost comparisons. All tuning reads dev and training prefixes only."""
from validate_core import *
import re

def sufficient(x,y,d,p,dist,gate,restricted,which):
    dist=dist.double()
    dist=dist/dist.sum(2,keepdim=True)
    mass=p[:,:,d].sum(-1)
    py=p.gather(2,y[:,:,None]).squeeze(2)
    qy=(dist[:,:,:-1]*(x[:,None,:]==y[:,:,None])).sum(2)
    neff=1-dist[:,:,-1]
    slope=qy*mass-neff*py*d[y] if restricted else qy-neff*py
    r=dict(mass=mass,g=gate.double(),p=py,s=slope)
    if which=='dev':
        copy=t.zeros_like(p).scatter_add_(2,x[:,None],dist[:,:,:-1])
        dy=copy*mass[:,:,None]-neff[:,:,None]*p*d if restricted else copy-neff[:,:,None]*p
        b=p-py[:,:,None];a=slope[:,:,None]-dy
        pos=t.where(a>0,b/a,-t.inf).amax(2)
        neg=t.where(a<0,b/a,t.inf).amin(2)
        pos[((a==0)&(b>0)).any(2)]=t.inf
        for strength in (.2,.6,.85):
            predicted=(p+strength*dy).argmax(-1)
            assert t.equal(predicted==y,(strength>=pos)&(strength<=neg))
        r['lo']=pos;r['hi']=neg
    return r
@t.inference_mode()
def collect(c,pp,donor,groups):
    by=defaultdict(list)
    result={}
    for group,keys in groups.items():
        for key in keys:by[key].append(group)
    for part in ('dev','guard_dev'):
        rows=defaultdict(list)
        d=load(part)
        d=take(d,np.argsort(d['len'],kind='stable'))
        begin=time.monotonic()
        for start,b in slices(tensorize(d),12 if part=='dev' else 4):
            if part=='dev':
                x=b['alias'];y=b['alt'][:,None];idx=(b['len']-1)[:,None]
            else:
                x=b['x']
                y=t.cat([x[:,1:],b['label'][:,None]],1)
                idx=t.arange(x.shape[1])[None].expand_as(x)
            k,h,z,p=frozen(c,x,idx,precise=True)
            for key,order in by.items():
                dist,gate,_=pp[key](k,h,z,idx)
                for group in order:
                    r=sufficient(x,y,donor,p,dist,gate,group=='protected',part)
                    rows[(group,key)].append(r)
        result[part]={key:{k:t.cat([r[k].flatten() for r in rr]) for k in rr[0]} for key,rr in rows.items()}
        print('matched dev',part,round(time.monotonic()-begin,2),flush=True)
    return result
def search(table,key,model):
    # For each target true probability and each competing token's margin are affine in g.
    biases=[-6.,-4.,-3.,-2.,-1.5,-1.,-.5,0.,.5,1.,1.5,2.,3.,4.,6.,'max']
    thrs=[(0.,1)]+[(s,power) for s in (.03,.06,.10,.15,.20,.25,.30,.40,.50,.60,.75,1.) for power in (1,2)]
    settings=[(b,tau,r) for b in biases for tau,r in thrs]
    all_scores={}
    cap=model.plan.cap
    for part in ('dev','guard_dev'):
        data=table[part][key]
        results=[]
        for bias in biases:
            gate=gate_value(data['g'],cap,data['mass'],bias,0.)
            variants=t.stack([gate if tau==0 else gate*t.clamp(data['mass']/tau,max=1).pow(pwr) for tau,pwr in thrs])
            if part=='dev':
                vals=((variants>=data['lo'])&(variants<=data['hi'])).double().mean(1)
            else:vals=-(t.log1p(variants*(data['s']/data['p']))).mean(1)
            results.extend(vals.tolist())
        all_scores[part]=results
    return [dict(group=key[0],model=key[1],bias=b,threshold=tau,power=r,accuracy=acc,cost=cost)
            for (b,tau,r),acc,cost in zip(settings,all_scores['dev'],all_scores['guard_dev'])]

@t.inference_mode()
def random_words(c,pointer,donor,cache):
    vocab=np.asarray([i for i in range(V) if re.fullmatch('Ġ[a-z]{2,}',TOK.id_to_token(i))])
    rng=np.random.default_rng(c.seed+3109)
    selected=rng.permutation(vocab)[:round(.8*len(vocab))].tolist()
    other=t.zeros(V,dtype=t.bool);other[selected]=True
    assert not (other&donor).any()
    tot=t.zeros(2,dtype=t.double);count=0
    for part in ['x','alias']:
        for i in range(0,128,12):
            b=take(cache[part],slice(i,i+12))
            samples=b['idx'][:,1:]
            h=b['h'][:,1:]
            p=F.linear(h,c.m.embedding.weight).double().softmax(-1)
            dist,gate,_=pointer(b['k'],h,b['z'][:,1:],samples)
            eta=gate.double()*(1-dist[:,:,-1].double())
            for j,mask in enumerate((donor,other)):
                tot[j]+=(p[:,:,mask].sum(-1)*eta).sum()
            count+=eta.numel()
    ratio=float(tot[0]/tot[1])
    assert 0<ratio<1
    return dict(seed=c.seed,selected=selected,ratio=ratio,desired=float(tot[0]/count),
                achieved=float(tot[1]*ratio/count),positions=count)

def build_frontier(c,pp,donor,folder):
    groups={'ordinary':['global','global85','direct','center','raw'],
            'largeOrdinary':['large','largeDirect','largeCenter'],
            'protected':['donate','directD','global85','direct']}
    table=collect(c,pp,donor,groups)
    rows=[]
    for group,keys in groups.items():
        for key in keys:rows.extend(search(table,(group,key),pp[key]))
    with open(folder/'frontier-dev.csv','w') as f:
        csvw=csv.DictWriter(f,fieldnames=list(rows[0]));csvw.writeheader();csvw.writerows(rows)
    target=next(r for r in rows if r['model']=='donate' and r['bias']==0 and r['threshold']==0)
    picked={}
    for family in groups:
        pool=[r for r in rows if r['group']==family]
        for budget,label in [(.003,'003'),(.005,'005'),(.010,'010'),(target['cost'],'equalCost')]:
            valid=[r for r in pool if r['cost']<=budget+1e-10]
            pick=min(valid,key=lambda r:(-r['accuracy'],r['cost'])) if valid else min(pool,key=lambda r:r['cost'])
            picked[family+'-'+label]={**pick,'on_budget':bool(valid)}
        valid=[r for r in pool if r['accuracy']>=target['accuracy']-.02]
        pick=min(valid,key=lambda r:(r['cost'],-r['accuracy'])) if valid else max(pool,key=lambda r:r['accuracy'])
        picked[family+'-equalAcc']={**pick,'on_budget':bool(valid)}
    cache=prepare_cache(c,training(128,c.seed),donor)
    info=dict(target=target,picked=picked,random=random_words(c,pp['donate'],donor,cache))
    info['short']={}
    short={}
    for key in ('raw','center','global','direct'):
        head,stats=train_pointer(c,cache,replace(pp[key].plan,exposures=128))
        short[key]=head.state_dict()
        info['short'][key]=stats
    t.save(short,CACHE/(folder.name+'-short.pt'))
    write_json(folder/'frontier-selection.json',info)
    for key,v in picked.items():print('match',key,v['model'],round(v['accuracy'],5),round(v['cost'],5),flush=True)
    return info
def additional(c,pp,donor,folder):
    path=folder/'frontier-selection.json'
    scratch=CACHE/(folder.name+'-short.pt')
    info=json.loads(path.read_text()) if path.exists() and scratch.exists() else build_frontier(c,pp,donor,folder)
    out=[Policy(tag,r['model'],'target' if r['group']=='protected' else 'global',r['bias'],r['threshold'],r['power'])
         for tag,r in sorted(info['picked'].items())]
    out.extend([Policy('randomMean','donate','randomMean'),Policy('randomEqual','donate','randomEqual'),
                Policy('donorEqual','donate','donorEqual')])
    short=t.load(scratch,map_location='cpu',weights_only=True)
    for key,stats in sorted(info['short'].items()):
        name='short-'+key
        pp[name]=Pointer(Mix(**stats['plan']),c.seed,stats['center']).eval()
        pp[name].load_state_dict(short[key])
        assert digest(pp[name])==stats['output']
        out.append(Policy(name,name))
    out.append(Policy('short-shift','short-raw',bias='center'))
    return out,info['random']
