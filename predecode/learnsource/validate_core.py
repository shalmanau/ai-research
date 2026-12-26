"""One shared frozen computation for paired final-block, gate and held-out text checks."""
from sparse import *
from dataclasses import dataclass
import gc

@dataclass(frozen=True)
class Policy:
    tag:str
    model:str
    kind:str='global'
    bias:object=0.
    threshold:float=0.
    def gate(self,g,head,mass):
        bias=self.bias
        if bias=='center':bias=head.center-1
        if bias=='raw':bias=1-head.center
        if not bias and not self.threshold:return g.double()
        return gate_value(g,head.plan.cap,mass,bias,self.threshold)

def build_models(c,heads,arms,folder):
    folder.mkdir(exist_ok=True,parents=True)
    check=modelcheck(c)
    write_json(folder/'equivalence.json',check)
    nmax=max(a.n for a in list(heads.values())+list(arms.values()))
    data=training(nmax,c.seed)
    d=donors(data)
    write_json(folder/'donors.json',dict(ids=t.where(d)[0].tolist(),terms=[TOK.id_to_token(int(v)) for v in t.where(d)[0]]))
    before=time.monotonic()
    pre={kind:c.precompute(data,kind,nmax) for kind in ('x','alias')}
    shared=prepare_cache(c,data,d,preloaded=pre)
    elapsed=time.monotonic()-before
    pointers={}
    terms={}
    stats=dict(seconds_shared=elapsed,input_contexts=nmax,views=2*nmax,seed=c.seed,heads={},terminal={})
    for key,a in heads.items():
        m,s=train_pointer(c,shared,a)
        pointers[key]=m
        stats['heads'][key]=s
    del shared
    for key,a in arms.items():
        m,s=learn(c,pre,data,a)
        terms[key]=m
        stats['terminal'][key]=s
    del pre
    write_json(folder/'training.json',stats)
    params={k:m.state_dict() for k,m in {**pointers,**terms}.items()}
    assert len(params)==len(pointers)+len(terms)
    t.save(params,CACHE/(folder.name+'-weights.pt'))
    print('peak MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)
    return pointers,terms,d

def restore_models(c,heads,arms,folder):
    stored=t.load(CACHE/(folder.name+'-weights.pt'),map_location='cpu',weights_only=True)
    s=json.loads((folder/'training.json').read_text())
    d=t.zeros(V,dtype=t.bool)
    d[json.loads((folder/'donors.json').read_text())['ids']]=True
    pp={}
    terms={}
    for key,a in heads.items():
        entry=s['heads'][key]
        assert entry['plan']==asdict(a)
        pp[key]=Pointer(a,c.seed,entry['center']).eval()
        pp[key].load_state_dict(stored[key]);assert digest(pp[key])==entry['output']
    for key,a in arms.items():
        entry=s['terminal'][key]
        assert entry['arm']==asdict(a)
        terms[key]=Last(c,a).eval()
        terms[key].load_state_dict(stored[key]);assert digest(terms[key])==entry['output']
    return pp,terms,d

def make_bundle(c,heads,arms,folder):
    if (CACHE/(folder.name+'-weights.pt')).exists() and (folder/'training.json').exists():
        return restore_models(c,heads,arms,folder)
    return build_models(c,heads,arms,folder)

class Runner:
    def __init__(self,c,pointers,terminal,donor,policies):
        self.c=c;self.pp=pointers;self.term=terminal;self.d=donor;self.policies=policies
        self.names=['base',*terminal.keys(),*[r.tag for r in policies]]
        assert len(set(self.names))==len(self.names)
        self.checks=[]
    @t.inference_mode()
    def batch(self,x,idx,y,other=None,verify=False):
        assert y.shape==idx.shape
        c=self.c
        h=c.before(x)
        k,post,z,p=frozen(c,x,idx,precise=True,h=h)
        base=Support(p,x,y,self.d)
        rows=[]
        def record(pred,prob,gate=None,cmp=None,pointed=None):
            assert (prob>0).all() and (prob<=1.+1e-10).all()
            row=dict(pred=pred,lp=prob.log(),gate=gate if gate is not None else t.zeros_like(prob))
            if cmp is not None:
                row['pair']=prob>cmp
                row['pointer_pair']=pointed if pointed is not None else t.full_like(prob,-1.)
            rows.append(row)
        record(base.best,base.py,cmp=p.gather(2,other[:,:,None]).squeeze(2) if other is not None else None)
        for tag,m in self.term.items():
            lp,_,_=m(h,x,idx)
            cmp=lp.gather(2,other[:,:,None]).squeeze(2).double().exp() if other is not None else None
            record(lp.argmax(-1),lp.gather(2,y[:,:,None]).squeeze(2).double().exp(),cmp=cmp)
        cache={}
        for rule in self.policies:
            head=self.pp[rule.model]
            if rule.model not in cache:cache[rule.model]=head(k,post,z,idx)[:2]
            dist,g=cache[rule.model]
            gate=rule.gate(g,head,base.mass)
            pred,py=base.score(dist,gate,rule.kind)
            if verify:
                err=base.audit(dist,gate,rule.kind)
                self.checks.append(dict(rule=rule.tag,prefix=len(x),queries=idx.numel(),max_error=err))
            if rule.kind=='target':
                assert (py[~self.d[y]]>=base.py[~self.d[y]]).all()
                assert (py>=(1.-head.plan.cap-1e-8)*base.py).all()
            cmp=None
            pointed=None
            if other is not None:
                # Direct probability for a specified foil. It is not a candidate restriction.
                dd=dist.double();dd=dd/dd.sum(-1,keepdim=True)
                q=(dd[:,:,:-1]*(x[:,None,:]==other[:,:,None])).sum(-1)
                qt=(dd[:,:,:-1]*(x[:,None,:]==y[:,:,None])).sum(-1)
                pointed=(qt>q).double()
                a=gate*(1-dd[:,:,-1]);b=gate
                if rule.kind in ('uniform','target'):b=gate*base.mass
                if rule.kind=='target':a=a*self.d[other]
                if rule.kind=='uniform':a=a*base.mass
                cmp=(1-a)*p.gather(2,other[:,:,None]).squeeze(2)+b*q
            record(pred,py,gate,cmp,pointed)
        return {k:t.stack([r[k] for r in rows]) for k in rows[0]}

def finish(runner,folder,tag,parts,batches,tic):
    row={k:t.cat([r[k] for r in batches],dim=1).cpu().numpy() for k in batches[0]}
    assert len(parts['doc'])==row['correct'].shape[1]
    result={}
    for key in ('correct','nll','pair','pointer_pair','gate','inside','outside','first','false','moved','broken','benefit'):
        if key in row:result[key]=row[key].mean(1)
    summary={}
    for j,name in enumerate(runner.names):
        summary[name]={k:float(v[j]) for k,v in result.items() if k!='pointer_pair' or v[j]>=0}
        if 'worst' in row:summary[name]['worst']=float(row['worst'][j].max())
        if 'book' in parts:
            summary[name]['by_book']=[float(row['correct'][j,parts['book']==i].mean()) for i in range(5)]
        print(tag,name,*[round(summary[name][k],5) for k in ('correct','nll','pair','outside','first') if k in summary[name]],flush=True)
    np.savez_compressed(folder/(tag+'.npz'),models=np.asarray(runner.names),**parts,**row)
    write_json(folder/(tag+'.json'),summary)
    write_json(folder/'dense-checks.json',runner.checks)
    print(tag,'elapsed',round(time.monotonic()-tic,2),'peak MiB',
         round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)
    return summary

def stories(runner,folder,part,alias=False):
    tic=time.monotonic()
    d=load(part)
    tag=part+('-alias' if alias else '-clean')
    out=[]
    for start,b in slices(tensorize(d),12):
        x=b['alias' if alias else 'x']
        y=b['alt' if alias else 'label'][:,None]
        other=takeh(x,b['dst'])[:,None]
        r=runner.batch(x,(b['len']-1)[:,None],y,other,verify=start==0)
        out.append(dict(pred=r['pred'][:,:,0].short(),correct=(r['pred']==y)[:,:,0],nll=-r['lp'][:,:,0],
                       pair=r['pair'][:,:,0],pointer_pair=r['pointer_pair'][:,:,0],gate=r['gate'][:,:,0]))
    cols={k:d[k] for k in ['doc','src','dst','len','label','alt']}
    return finish(runner,folder,tag,cols,out,tic)

def guard_set(runner,folder,part='guard'):
    tic=time.monotonic()
    d=load(part)
    out=[]
    vocab=t.tensor(sorted(ALL))
    donor=runner.d
    rates=[]
    nonnames=[]
    for start,b in slices(tensorize(d),4):
        x=b['x']
        y=t.cat([x[:,1:],b['label'][:,None]],1)
        idx=t.arange(x.shape[1])[None].expand_as(x)
        r=runner.batch(x,idx,y,verify=start==0)
        diff=r['lp'][0]-r['lp']
        non=~t.isin(y,vocab)
        rates.append(donor[y].float().mean(1))
        nonnames.append(non.float().mean(1))
        flags=t.isin(r['pred'],vocab)&non
        out.append(dict(correct=(r['pred']==y).double().mean(2),nll=-r['lp'].mean(2),false=flags.double().mean(2),
              gate=r['gate'].mean(2),inside=(diff*donor[y]).mean(2),outside=(diff*~donor[y]).mean(2),
              worst=diff.max(2).values,broken=((diff>1e-10)&~donor[y]).double().mean(2),
              benefit=((diff< -1e-10)&~donor[y]).double().mean(2)))
    cols=dict(doc=d['doc'],donor_rate=t.cat(rates).numpy(),notname=t.cat(nonnames).numpy())
    return finish(runner,folder,part,cols,out,tic)

def book_set(runner,folder,mode):
    if mode in ('original','changed'):
        records=[r for r in json.loads((CACHE/'cbt_cases.json').read_text()) if r['kind']==mode]
    else:records=json.loads((CACHE/f'cbt-{mode}.json').read_text())
    cases=sorted(records,key=lambda r:(len(r['y']),r['doc']))
    firstchar=t.tensor([not (TOK.decode([i]) or ' ')[0].isalnum() for i in range(V)])
    out=[];tic=time.monotonic()
    for start in range(0,len(cases),12):
        b=cases[start:start+12]
        n=len(b)
        q=t.tensor([len(r['x'])-1 for r in b])
        lengths=t.tensor([len(r['y']) for r in b])
        L=int((q+1+lengths).max());w=int(lengths.max())
        x=t.zeros((n,L),dtype=t.long)
        y=t.zeros((n,w+1),dtype=t.long)
        for i,r in enumerate(b):
            ids=r['x']+r['y']
            x[i,:len(ids)]=t.tensor(ids)
            y[i,:len(r['y'])]=t.tensor(r['y'])
        idx=t.minimum(q[:,None]+t.arange(w+1)[None],(q+lengths)[:,None])
        valid=t.arange(w+1)[None]<lengths[:,None]
        r=runner.batch(x,idx,y,verify=start==0)
        pred=r['pred']
        boundary=firstchar[pred[:,t.arange(n),lengths]]
        exact=((pred==y)|~valid).all(2)&boundary
        out.append(dict(pred=pred[:,:,0].short(),first=pred[:,:,0]==y[:,0],correct=exact,
                       nll=-(r['lp']*valid).sum(2),gate=r['gate'][:,:,0],boundary=boundary))
        if (start+12)%600==0:print('CBT',mode,start+12,round(time.monotonic()-tic,2),flush=True)
    keys=('doc','book','location','recoded')
    cols={k:np.asarray([r.get(k,-1) for r in cases]) for k in keys}
    cols.update(tokens=np.asarray([len(r['y']) for r in cases]),answer=np.asarray([r['y'][0] for r in cases]))
    return finish(runner,folder,'cbt-'+mode,cols,out,tic)
