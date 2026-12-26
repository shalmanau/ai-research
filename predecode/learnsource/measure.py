"""Clean, counterfactual and source-sensitivity measurements. No candidate mask."""
from model import *
def from_plan(c):
    m=Model(c)
    if c.arm!='base':
        state=t.load(CACHE/(c.key()+'.pt'),map_location='cpu',weights_only=True)
        m.load_state_dict(state)
    return m.eval()
def slices(d,size=16):
    for i in range(0,len(d['x']),size):
        b=take(d,slice(i,i+size))
        length=int(b['len'].max())
        for col in ['x','alias','mask']:b[col]=b[col][:,:length]
        yield i,b
def join(rows):
    return {k:t.cat([r[k] for r in rows]).cpu().numpy() for k in rows[0]}
@t.inference_mode()
def evaluate(model,d,alias=False,response=False):
    chunks=[]
    for i,b in slices(tensorize(d)):
        x=b['alias' if alias else 'x']
        y=b['alt' if alias else 'label']
        q=b['len']-1
        src=b['src']
        dst=b['dst']
        assert t.equal(takeh(x,src),y)
        h=model(x)
        lp=model.logp(h,x,q[:,None])[:,0]
        pred=lp.argmax(-1)
        p=takeh(lp,y)
        prev=takeh(x,dst)
        lother=takeh(lp,prev)
        allnames=lp.index_select(1,t.tensor(sorted(ALL))).logsumexp(-1).exp()
        row=dict(doc=b['doc'],length=q+1,source=src,dst=dst,answer=y,other=prev,guess=pred,correct=(pred==y),
                 contrast=p-lother,rank=1+(lp>p[:,None]).sum(1),nll=-p,lexical_mass=allnames)
        if response:
            r=signal(70551+i,x)*b['mask'].unsqueeze(-1)
            eps=model.cfg.eps
            hpair=model(t.cat([x,x]),eps*t.cat([r,-r]))
            a,z=takeh(hpair,t.cat([q,q])).chunk(2)
            v=(a-z)/(2*eps*model.out_scale)
            right=(v*takeh(r,src)).mean(1)
            wrong=(v*takeh(r,dst)).mean(1)
            row.update(proj=right,control=wrong,advantage=right-wrong,rms=v.square().mean(1).sqrt())
        chunks.append(row)
    return join(chunks)
@t.inference_mode()
def guard(model,d):
    rows=[]
    for _,b in slices(tensorize(d),size=4):
        x=b['x']
        y=t.cat([x[:,1:],b['label'][:,None]],1)
        lp=model.logp(model(x),x,t.arange(x.shape[1])[None].expand_as(x))
        pred=lp.argmax(-1)
        names=t.tensor(sorted(ALL))
        mask=t.isin(y,names)
        bad=t.isin(pred,names) & ~mask
        rows.append(dict(doc=b['doc'],nll=-lp.gather(2,y[:,:,None]).squeeze(2).mean(1),
                        correct=(pred==y).float().mean(1),false_n=bad.sum(1),nonname_n=(~mask).sum(1)))
    return join(rows)
def summary(table):
    s={k:float(np.mean(table[k])) for k in ('nll','correct','contrast','lexical_mass','proj','control','advantage','rms') if k in table}
    if 'contrast' in table:
        nonlast=table['source']<table['dst']
        s.update(pair=float((table['contrast']>0).mean()),first=float(table['correct'][nonlast].mean()),
                 last=float(table['correct'][~nonlast].mean()))
    if 'false_n' in table:s['false_name']=float(table['false_n'].sum()/table['nonname_n'].sum())
    s['n']=len(table['doc'])
    return s
def measure(model,folder,split,probe=False):
    folder=Path(folder)
    name=model.cfg.key()
    d=load(split)
    results={}
    for part in ('clean','alias','guard'):
        t0=time.monotonic()
        if part=='guard':
            if split=='many':continue
            tab=guard(model,load('guard_dev' if split=='dev' else 'guard'))
        else:tab=evaluate(model,d,part=='alias',probe and part=='alias')
        tag=f'{split}-{part}'
        np.savez_compressed(folder/(name+'-'+tag+'.npz'),**tab)
        results[tag]=summary(tab)
        print(name,tag,{k:round(v,5) for k,v in results[tag].items()},round(time.monotonic()-t0,2),flush=True)
    write_json(folder/(name+'-'+split+'.json'),results)
    return results
if __name__=='__main__':
    folder=Path('pilot')
    for c in [Plan(arm='base'),Plan(arm='clean'),Plan(arm='noise'),Plan(arm='jac'),Plan(arm='clean',exposures=1024)]:
        m=from_plan(c)
        measure(m,folder,'dev',True)
