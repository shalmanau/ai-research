"""Language evaluation: can the same past be read at different receiver depths?"""
from localtime import *
from timegrid import readout,ids,record
from test_localtime import verify
def variants(m,u,slots,p,klist,mode='foreign',rules=('repeat','end','phase','kv','vk'),short=False):
    """Fixed past with p loops per token. Same query text with different requested compute budgets."""
    x,y=u.split([u.shape[1]*3//4,u.shape[1]-u.shape[1]*3//4],1)
    first=slots[mode]
    q=LocalTime(m,first)
    a=q.consume(x,p)
    # The past is immutable. Trial completions return activations only.
    baseline=LocalTime(m,None)
    a0=baseline.consume(x,p)
    home=LocalTime(m,first)
    a1=home.consume(x,p,m.L) if p!=m.L else a
    if p==m.L:home=q
    for k in klist:
        assert q.width==x.shape[1] and q.entries()==x.shape[1]*p
        if p==k:
            yield k,'uniform','natural',a0,baseline.consume(y,k,keep=False)
            yield k,'uniform','fixed10',a1,home.consume(y,k,m.L,keep=False)
            yield k,'uniform','active',a,q.consume(y,k,k,keep=False)
            continue
        for rule in rules:
            yield k,rule,'variable',a,q.consume(y,k,k,rule,keep=False)
            yield k,rule,'as-prefix',a,q.consume(y,k,p,rule,keep=False)
            if short:continue
            yield k,rule,'no-slot',a0,baseline.consume(y,k,rule=rule,keep=False)
            if p!=m.L:yield k,rule,'fixed10',a1,home.consume(y,k,m.L,rule,keep=False)
            if k!=m.L:yield k,rule,'fixed-prefix',a1,home.consume(y,k,k,rule,keep=False)
    assert q.width==x.shape[1] and q.tokens==x.shape[1]*p
def report(dest,stats,meta,idx):
    # A record covers precisely one suffix. Gold labels and the network are identical within each experiment.
    f=dest/f'suffix-{idx}.npz'
    np.savez_compressed(f,stats=stats)
    out=[]
    for j,(s,d) in enumerate(zip(stats,meta)):
        a,b,c,k=s.astype('d').mean((0,1))
        out.append(dict(**d,piece=f.name,idx=j,count=s.shape[0]*s.shape[1],agree=a*100,accuracy=b*100,nll=c,kl=k,ppl=np.exp(c)))
    return out
@t.no_grad()
def pilot(m,dest,split='validation',n=1,T=64,offset=0,short=True):
    path=Path(dest);path.mkdir(parents=True,exist_ok=True)
    u=ids(m,split,n=n,T=T,offset=offset)
    z,_=m.trajectory(u,10)
    outputs=m.exit(z[-1])
    C=3*T//4;gold=outputs[:,C:];v=u[:,C:]
    slots=build_slots(m,full=(not short))
    tasks=[(8,[8,10,6]),(10,[8])] if short else [(p,[6,8,10]) for p in (6,8,10)]
    rows=[];seen=set();pending=[];meta=[];start=time.monotonic();part=0
    def add(mode,p,k,rule,name,y):
        key=mode,p,k,rule,name
        assert key not in seen;seen.add(key)
        pending.append(m.exit(y));meta.append(dict(domain=split,slot=mode,p=p,k=k,rule=rule,method=name,context=C,targets=T-C-1))
    def flush():
        nonlocal part
        if not pending:return
        a=readout(m,gold,v,t.stack(pending),offset=0)
        assert np.isfinite(a).all()
        group=report(path,a,meta,part);rows.extend(group)
        for q in group:print(q['slot'],q['p'],q['k'],q['rule'],q['method'],round(q['kl'],4),round(q['nll'],4),round(q['agree'],3),flush=True)
        record(path,rows);part+=1;pending.clear();meta.clear()
        print('stage',part,'elapsed',round(time.monotonic()-start,1),flush=True)
    for k in [6,8,10]:add('none',k,k,'uniform','ref',z[k][:,C:])
    for name in slots:
        for p,klist in tasks:
            rules=['repeat','end'] if short else ['repeat','end','phase','kv','vk','last']
            for k,rule,how,x,y in variants(m,u,slots,p,klist,name,rules,short):
                add(name,p,k,rule,how,y)
                if len(pending)>=8:flush()
            flush()
    return rows
if __name__=='__main__':
    t.set_num_threads(1);m=Llama()
    u=ids(m,'validation',1,12)
    verify(m,u,full=False)
    pilot(m,'reports/native/hybrid')
