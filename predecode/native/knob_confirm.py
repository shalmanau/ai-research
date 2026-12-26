"""Static BF16 scalar changes. All main forward passes are literal repeated use of the changed tensor."""
from knob_model import *
from dose_confirm import specimens,early,sweep,expand
from longtexts import digest
import os,json
def controls(m,op):
    w=share(m)[op.matrix]
    assert w.ndim==2
    r,c=op.row,op.col
    for name,i,j in [('left',r,c-1),('right',r,c+1),('previous',r-1,c),('following',r+1,c)]:
        before=float(w[i,j])
        yield name,Edit(op.matrix,i,j,before,bf(before+op.delta))
    rng=np.random.default_rng(433741)
    for k in range(5):
        i,j=rng.integers(w.shape)
        before=float(w[i,j])
        yield 'random'+str(k),Edit(op.matrix,int(i),int(j),before,bf(before+op.delta))
def readout_plan(m):
    choice=json.load(open('signals/choice.json'))
    plan={'solo':as_edit(choice['single'])}
    for k,a in choice['dual'].items():
        if k!='10':plan['dial'+k]=as_edit(a)
    plan['noise']=as_edit(json.load(open('signals/noise-choice.json')))
    other=Path('signals/message-choice.json')
    if other.exists():
        for key,a in json.load(open(other)).items():plan['ax-'+key]=as_edit(a)
    # The unmodified model defines same-amplitude control assignments for both major dials.
    a=plan['dial8']
    plan['az']=Edit(*a.address,a.before,-24.)
    aux={'az-mirror':Edit(*a.address,a.before,bf(a.before-plan['az'].delta))}
    for key in ('solo','dial8','az'):
        for name,op in controls(m,plan[key]):aux[key+'-'+name]=op
    return plan,aux
def blocks(m,u,plan,aux,q,chunk=2):
    z,_=m.trajectory(u,12)
    full=m.exit(z[10])
    out={};memo={}
    def add(key,tensor):
        assert key not in out
        out[key]=tensor
    for k in range(7,13):add('raw@'+str(k),m.exit(z[k]))
    add('head@8',m.exit(early(m,z[0],8)))
    _,_,pulse=next(sweep(m,z,[('pulse','standard',3*expand(m,q))],[8],cap=len(u)))
    add('pulse@8',m.exit(pulse))
    for label,op in plan.items():
        when=list(range(7,13)) if label in ['dial8','dial12','solo','noise','az'] else [int(label[4:])] if label.startswith('dial') else [8]
        if any((op,k) not in memo for k in when):
            set_value(m,op)
            try:
                zz,_=m.trajectory(u,max(when))
                for k in when:memo[op,k]=m.exit(zz[k])
            finally:set_value(m,op,True)
        for k in when:add(label+'@'+str(k),memo[op,k])
    test=[]
    for label in ('solo','dial8','az'):
        for mode in ('first','other'):
            test.append((label+'-'+mode,plan[label],mode))
    test.extend((k,v,'both') for k,v in aux.items())
    for i in range(0,len(test),chunk):
        work=test[i:i+chunk]
        names,ops,scope=map(list,zip(*work))
        _,vals=next(run_arms(m,z[0],ops,8,modes=scope))
        for key,v in zip(names,vals):add(key+'@8',m.exit(v))
    # No readout before the fourth position, and no loss term from the last position.
    stats=[]
    values=list(out.values())
    for i in range(0,len(values),16):
        stats.append(readout(m,full,u,t.stack(values[i:i+16]),offset=4))
    return list(out),np.concatenate(stats)
@t.no_grad()
def run(dest,dev='cpu',quick=False,bs=4):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m=Llama(dev);plan,aux=readout_plan(m)
    path=Path('signals/dose.f32')
    q=t.as_tensor(np.fromfile(path,dtype='<f4'),device=m.dev)
    assert q.shape==(132,)
    rules={k:op.summary() for k,op in {**plan,**aux}.items()}
    (dest/'plan.json').write_text(json.dumps(rules,indent=2))
    t0=time.monotonic()
    for tag in (('test',) if quick else ('book','test','news')):
        u,manifest=specimens(m,tag)
        if quick:u=u[:1,:10]
        (dest/(tag+'.json')).write_text(json.dumps(manifest,indent=2))
        print('begin',tag,digest(u),flush=True)
        arms=None;records=[]
        for i in range(0,len(u),bs):
            X=t.as_tensor(u[i:i+bs],device=m.dev)
            labels,data=blocks(m,X,plan,aux,q)
            if arms is None:arms=labels
            assert np.isfinite(data).all() and labels==arms
            records.append(data)
            np.savez_compressed(dest/(tag+'.npz'),methods=arms,stats=np.concatenate(records,axis=1))
            print(tag,i+len(X),len(arms),round(time.monotonic()-t0,2),flush=True)
