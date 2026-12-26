"""Three equal biases, a single control coordinate, and two sides of the time limit."""
from dose import *
from longtexts import documents,digest
from hstart import sample
import json
def fresh(tok,unused):
    books,signature=documents('pg')
    assert len(books)==100 and len(unused)==68
    rng=np.random.default_rng(81459)
    u=[];index=[]
    for i in rng.permutation(sorted(unused)):
        text=tok.encode(books[i],add_special_tokens=False).ids
        if len(text)<4224:continue
        pos=int(rng.integers(2048,len(text)-2176+1))
        u.append(text[pos:pos+128]);index.append([int(i),pos])
        if len(u)==32:break
    assert len(u)==32 and len(set(k for k,i in index))==32
    return np.asarray(u,'int64'),index
def specimens(m,tag):
    proof=json.load(open('signals/sources.json'))
    if tag=='book':
        u,rows=fresh(m.tok,set(range(100))-set(proof['excluded']))
        meta={'book_offsets':rows}
    else:
        d=sample(m,tag)[tag+'_extra'];u=d['ids']
        meta=dict(rows=digest(d['rows']),clusters=digest(d['clusters']))
    assert proof[tag]==digest(u)
    return u,dict(**meta,ids=digest(u))
def donor(m,id0):
    v,_=signal(m,m.E[t.tensor([id0],device=m.dev)].float(),8)
    y=v.reshape(1,8,2,2,3,128)[0,:,0,1,1]
    return (y[5:8]-y[3:6]).double().mean(0).float()
def more(m,q,d):
    z=q.clone()
    z[:128]=donor(m,17)
    cases=[('ID17','standard',3*expand(m,z))]
    z=q.clone()
    z[-4:]=1.
    cases.append(('unit-read','standard',3*expand(m,z)))
    for k in ['all','sender','both','late']:
        cases.append((k,k,3*d))
    for k in range(5):
        ix=np.random.default_rng(74425+k).permutation(128)
        z=q.clone();z[:128]=q[t.as_tensor(ix,device=m.dev)]
        control=expand(m,z);control*=d.norm()/control.norm()
        cases.append(('permuted'+str(k),'standard',3*control))
    return cases
def assess(m,u,q,d,known,extra,full=True):
    z,_=m.trajectory(u,12)
    goal=m.exit(z[10]);result={};ticks=range(7,13)
    def score(key,k,h):
        name=key+'@'+str(k);assert name not in result
        data=addstats(m,u,goal,h)
        assert np.isfinite(data).all()
        result[name]=data
    for k in ticks:score('0',k,z[k])
    for k in [7,8,9]:score('advance',k,early(m,z[0],k))
    # Counterfactual timing, determined before any book or AA clock scores are computed.
    cases=[(str(b),'standard',b*d) for b in (-3,-1.5,1.5,3,4.5)]
    for name,k,h in sweep(m,z,cases,ticks,cap=len(u)):score(name,k,h)
    for name,k,h in sweep(m,z,extra if full else extra[:2],[8],cap=len(u)):score(name,k,h)
    B=t.as_tensor(known,device=m.dev)
    h=z[3]
    for i,b in enumerate(B):
        for j in (0,1):
            h=h+addend(m,h,2*j)
            h=t.cat([h[:,:1],h[:,1:]+b[j]],1)
            h=h+addend(m,h,2*j+1)
    score('all-delta',8,h)
    return result
def export(out,tag,table):
    keys=list(table)
    raw=np.stack([np.concatenate(table[k],0) for k in keys])
    np.savez_compressed(out/(tag+'.npz'),stats=raw,keys=np.array(keys))
    rows=[row(key.split('@')[0],int(key.split('@')[1]),x) for key,x in zip(keys,raw)]
    write(out/(tag+'.csv'),rows)
@t.inference_mode()
def run(dest,dev='cpu',tags=('book','test','news'),bs=6,smoke=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=model('llama',dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    file=Path('signals/dose.f32');q=t.as_tensor(np.fromfile(file,'<f4'),device=m.dev)
    d=expand(m,q)
    known=np.load('signals/coef.npz')['bias']
    choices=more(m,q,d)
    assert len(choices)==11
    # The checkpoint is always evaluated without a second model, adapters or teacher logits in the forward pass.
    for tag in tags:
        obs={};t0=time.monotonic()
        u,meta=specimens(m,tag)
        print('begin',tag,meta['ids'],flush=True)
        if smoke:u=u[:1,:16]
        (dest/(tag+'.json')).write_text(json.dumps(meta,indent=2))
        n=0
        for i in range(0,len(u),bs):
            batch=t.as_tensor(u[i:i+bs],device=m.dev)
            result=assess(m,batch,q,d,known,choices,not smoke)
            if obs:assert list(obs)==list(result)
            for key,x in result.items():obs.setdefault(key,[]).append(x)
            n+=len(batch);export(dest,tag,obs)
            print(tag,n,len(result),round(time.monotonic()-t0,1),flush=True)
