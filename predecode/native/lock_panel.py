"""All prefix histories fixed. Compare F2 versus F0 conditional on R∈{0,2}."""
from lockstep import *
from longtexts import digest,documents
from hstart import sample
from timegrid import readout
import json,time,hashlib
def books(tok,excluded):
    assert len(set(excluded))==64
    raw,identifier=documents('pg')
    assert len(raw)==100
    chosen=sorted(set(range(100))-set(excluded));rng=np.random.default_rng(69279)
    table=[];X=[]
    for i in rng.permutation(chosen):
        a=tok.encode(raw[i],add_special_tokens=False).ids
        if len(a)<512:continue
        pos=int(rng.integers(192,len(a)-320+1))
        table.append([int(i),pos]);X.append(a[pos:pos+128])
        if len(table)==24:break
    assert len(table)==24 and not set(k for k,i in table)&set(excluded)
    return np.array(X,dtype=np.int64),table
def inputs(m,key,setup):
    if key=='book':
        u,rows=books(m.tok,setup['excluded'])
        assert rows==setup['book_offsets']
    else:u=sample(m,key)[key+'_extra']['ids']
    assert digest(u)==setup[key]
    return u

def batch(m,X,bias,arms,start=32,cap=12,check=False):
    a=X[:,:-1]
    ref,hist=get_buffer(m,a)
    ref=m.exit(ref[:,start:])
    bank=[ref,m.exit(live_first(m,a)[:,start:])]
    names=['full','live']
    for i in range(0,len(arms),max(1,cap//len(X))):
        sub=arms[i:i+max(1,cap//len(X))]
        v=replay(m,a,hist,sub,start,bias)
        bank.extend(m.exit(y) for y in v)
        names.extend(o.name for o in sub)
    if check:
        h,_=m.enter(a)
        for j in range(8):h=m.step(h,None,j)
        q=m.exit(h[:,start:])
        rel=float((q-bank[2]).norm()/q.norm())
        print('raw 8 relative',rel,flush=True)
        assert rel<.0002
    assert len(names)==len(set(names))
    scores=readout(m,padding(ref),X[:,start:],padding(t.stack(bank),2),offset=0)
    assert np.isfinite(scores).all()
    return names,scores

@t.inference_mode()
def run(dest,dev='cpu',quick=False,batch_size=4):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    metadata=json.load(open('signals/setup.json'))
    m=Llama(dev)
    raw=Path('signals/dose.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    b=expand132(m,np.frombuffer(raw,'<f4').copy())
    arms=list(family())
    tic=time.monotonic()
    (dest/'sources.json').write_text(json.dumps(metadata,indent=2))
    for key in (('test',) if quick else ('book','test','news')):
        u=inputs(m,key,metadata)
        if quick:u=u[:1,:12]
        start=5 if quick else 32
        print('begin',key,digest(u),flush=True)
        nums=[];names=None
        for i in range(0,len(u),batch_size):
            X=t.as_tensor(u[i:i+batch_size],device=m.dev)
            methods,scores=batch(m,X,b,arms,start,cap=12,check=i==0)
            if names is None:names=methods
            else:assert names==methods
            nums.append(scores)
            stats=np.concatenate(nums,axis=1)
            np.savez_compressed(dest/(key+'.npz'),methods=names,stats=stats)
            print('scored',key,len(names),stats.shape[1],round(time.monotonic()-tic,2),flush=True)
