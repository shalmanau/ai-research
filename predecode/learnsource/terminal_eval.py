"""Audit final-operator identity, then score many treatments on mechanically shared states."""
from terminal import *
from collections import defaultdict

def modelcheck(c):
    d=tensorize(load('train',4))
    x=d['x'][:,:64]
    s=t.tensor([1,4,10,20,60])[None].expand(len(x),-1)
    with t.inference_mode():
        h=c.before(x)
        hp=c.base(x)
        z=c.base.logp(hp,x,s)
        a=Last(c,Arm('base'))
        z2,h2,_=a(h,x,s)
        err=float((z-z2).abs().max())
        hidden_err=float((takeh(hp,s)-h2).abs().max())
        assert err<.0002 and hidden_err<.001,(err,hidden_err)
        x2=x.clone()
        x2[:,21:]=t.arange(21,64)+2
        z3,_,_=a(c.before(x2),x2,s)
        causal=float((z2[:,:4]-z3[:,:4]).abs().max())
        assert causal<1e-5,causal
        print('equivalence',c.seed,err,hidden_err,causal,flush=True)
        return {'max_abs_logp':err,'max_abs_hidden':hidden_err,'max_abs_future':causal}
def target_table(lp,b,x,y):
    # All predictions use all 4096 words, with no supplied candidate mask.
    p=takeh(lp,y)
    pred=lp.argmax(-1)
    prev=takeh(x,b['dst'])
    return dict(doc=b['doc'],length=b['len'],source=b['src'],dst=b['dst'],answer=y,other=prev,guess=pred,
                correct=(pred==y),contrast=p-takeh(lp,prev),rank=1+(lp>p[:,None]).sum(1),
                nll=-p,lexical_mass=lp[:,sorted(ALL)].logsumexp(-1).exp())
@t.inference_mode()
def eval_all(c,models,part,folder,guard_size=None,limit=None):
    tic=time.monotonic()
    isguard=part.startswith('guard')
    data=load(part,guard_size if isguard else limit)
    d=tensorize(data)
    tables=defaultdict(list)
    for k,b in slices(d,4 if isguard else 12):
        if isguard:
            x=b['x']
            h=c.before(x)
            idx=t.arange(x.shape[1])[None].expand_as(x)
            y=t.cat([x[:,1:],b['label'][:,None]],1)
            ish=t.tensor(sorted(ALL))
            other=~t.isin(y,ish)
            for name,m in models.items():
                lp,_,_=m(h,x,idx)
                pred=lp.argmax(-1)
                bad=t.isin(pred,ish)&other
                tables[name].append(dict(doc=b['doc'],nll=-lp.gather(2,y[:,:,None]).squeeze(2).mean(1),
                                   correct=(pred==y).float().mean(1),false_n=bad.sum(1),nonname_n=other.sum(1)))
        else:
            x=t.cat([b['x'],b['alias']])
            h=c.before(x)
            idx=(b['len']-1).repeat(2)[:,None]
            for name,m in models.items():
                lp,_,_=m(h,x,idx)
                old,new=lp[:,0].chunk(2)
                plain=target_table(old,b,b['x'],b['label'])
                alias=target_table(new,b,b['alias'],b['alt'])
                delta=new-old
                source=.5*(takeh(delta,b['alt'])-takeh(delta,b['label']))
                distract=.5*(takeh(delta,alias['other'])-takeh(delta,plain['other']))
                metrics=dict(doc=b['doc'],source_effect=source,distract_effect=distract,
                             selected=(source>distract),advantage=source-distract,joint=plain['correct']&alias['correct'])
                for label,row in [('clean',plain),('alias',alias)]:
                    metrics.update({label+'_'+k:v for k,v in row.items() if k!='doc'})
                tables[name].append(metrics)
    summaries={}
    for name,rows in tables.items():
        tab=join(rows)
        np.savez_compressed(folder/f'{name}-{part}.npz',**tab)
        if isguard:
            s=summary(tab)
            print('guard',name,round(s['nll'],5),round(s['false_name'],5),flush=True)
        else:
            s={k:float(np.mean(tab[k])) for k in ['source_effect','distract_effect','selected','advantage','joint']}
            for key in ('clean','alias'):
                d={k[len(key)+1:]:v for k,v in tab.items() if k.startswith(key+'_')}
                d['doc']=tab['doc']
                s[key]=summary(d)
            print('scores',part,name,*[round(x,4) for x in [s['clean']['correct'],s['alias']['correct'],s['joint'],
                  s['alias']['pair'],s['alias']['first'],s['alias']['last'],s['advantage']]],flush=True)
        summaries[name]=s
    print('timing',part,round(time.monotonic()-tic,2),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,flush=True)
    write_json(folder/f'summary-{part}.json',summaries)
    return summaries

def estimate(seed,arms,folder):
    folder.mkdir(exist_ok=True,parents=True)
    c=Core(seed)
    check=modelcheck(c)
    write_json(folder/'equivalence.json',check)
    nmax=max(a.n for a in arms)
    d=training(nmax,seed)
    cache={}
    costs={}
    for which in ('x','alias','plus','minus'):
        n=max((a.n for a in arms if which in a.pairs),default=0)
        if n>0:
            tic=time.monotonic()
            cache[which]=c.precompute(d,which,n)
            costs[which]={'count':n,'seconds':time.monotonic()-tic}
    write_json(folder/'features.json',costs)
    models={}
    for a in arms:
        key=a.key()
        assert key not in models
        models[key],stats=learn(c,cache,d,a)
        if stats:write_json(folder/(key+'.json'),stats)
    return c,models
