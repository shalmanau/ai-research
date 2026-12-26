"""Measure whether a virtual time signal can reinterpret a shorter real history."""
from localtime import *
from timegrid import readout
from codebook import write
from pathlib import Path
import numpy as np,time,json
def reuse(m,u,slots,light=False):
    """Gold history u[:C] is cached exactly once for each prefill condition.

    First target is the NEXT token after u[:, C], the first suffix query.
    """
    C=3*u.shape[1]//4
    x=u[:,:C];y=u[:,C:-1]
    bank=slots['foreign']
    l=m.L
    assert l==10 and C>=4
    def make(p,how):
        base=LocalTime(m,bank if how!='plain' else None)
        base.consume(x,p,p if how=='active' else m.L)
        assert base.entries()==C*p
        return base
    def plain(layer,v):return layer.consume(y,v,keep=False)
    for p in (8,10,6):
        prior=make(p,'active');no=make(p,'plain')
        own=make(p,'fixed') if p!=m.L else prior
        dirs={8:[10,6],10:[8],6:[10]}[p]
        def record(q,k,rule,slot,when='active'):
            how=q.rule if rule=='uniform' else rule
            h=q.consume(y,k,when,how,keep=False)
            assert q.width==C and q.entries()==C*p
            return (p,k,rule,slot,m.exit(h))
        yield record(no,p,'uniform','natural')
        yield record(prior,p,'uniform','active')
        if p!=m.L:yield record(own,p,'uniform','static',l)
        for k in dirs:
            for rule in (['repeat','end'] if light else ['repeat','end','phase','kv','vk']):
                # The virtual slot either keeps the original early advance, or follows the new budget.
                yield record(prior,k,rule,'active')
                yield record(prior,k,rule,'old',p)
                yield record(no,k,rule,'no-slot')
                if rule in ('repeat','end'):
                    if p!=l:yield record(own,k,rule,'static',l)
                    if p!=l and k!=l:yield record(own,k,rule,'late-only')
    if light:return
    # Generalization controls for 8 --> 10 only. Every baseline uses exactly 8 real blocks in the past.
    for source in ('mean','startmean'):
        previous=LocalTime(m,slots[source]);previous.consume(x,8,8)
        for mode,show in [('active',10),('old',8)]:yield (8,10,source,mode,m.exit(previous.consume(y,10,show,keep=False)))
@t.no_grad()
def evaluate(m,u,slots,light=False):
    C=3*u.shape[1]//4
    z,_=m.trajectory(u,10)
    ref=m.exit(z[-1])
    keys=[];stats=[];items=[]
    def flush():
        if not items:return
        # The suffix hidden states omit the unused final prompt word.
        pad=t.zeros_like(ref[:,-1:])
        bank=t.stack([t.cat([x,pad],1) for x in items])
        stats.append(readout(m,ref[:,C:],u[:,C:],bank,offset=0))
        items.clear()
    for p,k,rule,slot,o in reuse(m,u,slots,light):
        key=(p,k,rule,slot)
        assert key not in keys
        if slot=='natural':
            r=m.exit(z[p][:,C:-1])
            err=float((o-r).norm()/r.norm())
            assert err<.0005,(key,err)
        keys.append(key);items.append(o)
        if len(items)>=8:flush()
    flush()
    a=np.concatenate(stats)
    assert a.shape==(len(keys),len(u),u.shape[1]-C-1,4) and np.isfinite(a).all()
    return keys,a
def save(out,arrays,tags,src,T=128):
    table=[]
    obs=np.concatenate(arrays,axis=1)
    ctx=3*T//4
    assert obs.shape[2]==T-ctx-1
    for j,((p,k,rule,name),x) in enumerate(zip(tags,obs)):
        slots=0 if name in ('no-slot','natural') else 1
        a,b,d,e=x.astype('d').mean((0,1))
        table.append(dict(domain=src,idx=j,p=p,k=k,alignment=rule,slot=name,blocks=len(x),count=x.shape[0]*x.shape[1],
                       prefill_calls=p*ctx,query_calls=k*x.shape[1],cached_slot_calls=slots*10,agree=a*100,accuracy=b*100,nll=d,kl=e))
    write(out/(src+'.csv'),table)
    np.savez_compressed(out/(src+'.npz'),stats=obs,tags=np.array(tags))
@t.inference_mode()
def run(dest,dev='cpu',batch=8,light=False):
    from hstart import sample,digest
    m=Llama(dev);out=Path(dest);out.mkdir(parents=True,exist_ok=True)
    slots=build_slots(m,full=(not light));start=time.monotonic();record={}
    for key in ('test','news'):
        src=key+'_extra';seq=sample(m,key)[src]
        base=seq['ids'][:1] if light else seq['ids']
        record[src]=dict(ids_sha=digest(base),rows_sha=digest(seq['rows']),groups_sha=digest(seq['clusters']))
        (out/'map.json').write_text(json.dumps(record,indent=2))
        u=t.as_tensor(base,device=m.dev)
        arrays=[];tags=None
        for i in range(0,len(u),batch):
            keys,s=evaluate(m,u[i:i+batch],slots,light)
            if tags is None:tags=keys
            assert tags==keys
            arrays.append(s);save(out,arrays,tags,src)
            print(src,i+len(u[i:i+batch]),len(keys),round(time.monotonic()-start,1),flush=True)
def smoke():
    from test_cache import tiny
    import tempfile
    t.set_num_threads(1);t.manual_seed(3199)
    m=tiny()
    u=t.randint(0,len(m.E),(2,20))
    keys,s=evaluate(m,u,build_slots(m),True)
    with tempfile.TemporaryDirectory() as d:
        save(Path(d),[s],keys,'sample',T=20)
        a=np.load(Path(d)/'sample.npz')
        assert np.array_equal(a['stats'],s)
    print('admissible cases',len(keys),'shape',s.shape,flush=True)
if __name__=='__main__':smoke()
