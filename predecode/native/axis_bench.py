"""BP. Can an existing special token control recurrent computation after a single change?"""
from axis_prefix import t,np,F,Path,time,sys,core,gc,json,bf,Single
from axis_data import FILES,regenerate,names,signature,stacked,Tokenizer,get
from axis_pilot import candidates,apply,augmented
from types import SimpleNamespace
import hashlib

SPEC={'muon':(128000,101,0.052490234375,5024.),'ouro':(0,456,.072265625,231.)}
EDIT_MAT='model.layers.layers.0.mlp.up_proj.weight'

def network(tag,dest):
    if tag=='muon':
        from llama import Llama
        from source import sha
        assert sha(get('llama','model.safetensors'))=='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
        m=Llama('cpu')
        assert m.tok.token_to_id('<|begin_of_text|>')==SPEC[tag][0]
        return SimpleNamespace(model=m,embed=m.E,head=m.head,tok=m.tok,ln=m.exit,short=8,L=10,
                               step=lambda x:m.step(x,None,0),tag=tag)
    elif tag=='ouro':
        import ourdata
        m=core.load('ouro',Path('cache/bp'),dest)
        tok=ourdata.tokenizer()
        assert tok.token_to_id('<|begin_of_text|>')==SPEC[tag][0]
        return SimpleNamespace(model=m,embed=m.embedding,head=m.output,tok=tok,ln=m.read,short=3,L=4,
                               step=m.step,tag=tag)
    raise ValueError(tag)
def treatments(a):
    spec,winner,best=candidates(a.tag)
    b,j,u,v=SPEC[a.tag]
    assert int(best.abs().argmax())==j and float(best[j])==v
    assert (best!=0).sum()==1 and int((spec['one']!=0).sum())==1
    assert float(a.embed[b,j])==u and u==bf(u) and v==bf(v)
    assert a.embed.data_ptr()!=a.head.data_ptr()
    assert t.equal(a.embed[17],spec['token'])
    def alter(i,z):
        x=a.embed[b].detach().clone();x[i]=z
        assert (x!=a.embed[b]).sum()==1
        return x
    patch=alter(j,v)
    # The following controls all differ from the original BOS at exactly one scalar.
    mode={k:spec[k] for k in ('token','zero','round','one','norm','flip','other','axis4','axis16')}
    mode.update(bos=a.embed[b].detach().clone(),minus=spec['round']-spec['one'],nearest=best,
                negative=alter(j,-v),shift=alter((j+643)%a.embed.shape[1],v),patch=patch)
    return mode

def patched(a,u,k):
    b,j,u0,v=SPEC[a.tag]
    mat=a.embed
    assert float(mat[b,j])==u0 and not (u==b).any()
    # Ordinary embedding lookup including BOS. A full, actual edit, always undone afterward.
    try:
        mat[b,j]=v
        x=mat[t.cat((u.new_full((len(u),1),b),u),1)]
        out=apply(x,a.step,k)
        return a.ln(out[:,1:])
    finally:mat[b,j]=u0

def representations(a,u,mode,named=False):
    x=a.embed[u].float();k=a.short
    assert u.ndim==2 and not (u==SPEC[a.tag][0]).any()
    z=[x]
    for j in range(a.L):z.append(a.step(z[-1]))
    yield 'full',a.ln(z[-1])
    yield 'raw',a.ln(z[k])
    if a.L-k>1:yield 'next',a.ln(z[k+1])
    yield 'extrap',a.ln(z[k]+(a.L-k)*(z[k]-z[k-1]))
    # By causality z[2][:,:1] is the only vector borrowed from this trace.
    # It could equivalently be computed in advance on the first token alone.
    h=apply(t.cat((z[2][:,:1],x[:,1:]),1),a.step,k)
    yield 'lead',a.ln(h)
    if a.tag=='muon':
        cell=a.model.w[EDIT_MAT][3051,762]
        assert float(cell)==.49609375
        try:
            cell.fill_(-24.)
            y=apply(x,a.step,k)
        finally:cell.fill_(.49609375)
        yield 'az',a.ln(y)
    if named:
        v=mode['round'].expand(len(u),1,-1)
        yield 'delete',a.ln(apply(t.cat((v,x[:,1:]),1),a.step,k))
    yield 'patch',patched(a,u,k)
    if not named:
        for fix in ['bos','patch']:
            b=mode[fix].expand(len(u),1,-1)
            yield fix+'full',a.ln(apply(t.cat((b,x),1),a.step,a.L)[:,1:])
    # All remaining methods insert a whole position, none see a target label.
    for name,q in mode.items():
        if name=='patch':continue
        if named and name not in ('round','bos','one','nearest','zero'):continue
        yield name,augmented(a,u,{name:q},'prepend')[0]

def measurements(a,y,reps,rows=80,candidates=None):
    """Scores by token, not rounded logits or top-B approximations."""
    ys=y.reshape(-1)
    labels=list(reps)
    assert labels[0]=='full'
    values=[v.reshape(len(ys),-1) for v in reps.values()]
    scores=[];extra=[]
    for j in range(0,len(ys),rows):
        goal=ys[j:j+rows]
        tape=[];more=[]
        for i,v in enumerate(values):
            l=F.linear(v[j:j+rows],a.head)
            pred=l.argmax(1);log=l.log_softmax(1)
            if i==0:best=pred;ref=log;p=ref.exp()
            loss=-log.gather(1,goal[:,None])[:,0]
            div=(p*(ref-log)).sum(-1)
            tape.append(t.stack([loss,(pred==goal).float(),(pred==best).float(),div],-1))
            if candidates is not None:
                z=log[:,candidates]
                rank=1+(log> -loss[:,None]).sum(1)
                more.append(t.stack([pred.float(),rank.float(),candidates[z.argmax(1)].float(),z.logsumexp(1)],-1))
            del log,l
        scores.append(t.stack(tape).cpu().numpy())
        if more:extra.append(t.stack(more).cpu().numpy())
    stats=np.concatenate(scores,1)
    assert stats.shape==(len(labels),len(ys),4) and np.isfinite(stats).all() and stats[...,3].min()>-.00015
    return labels,stats,np.concatenate(extra,1) if extra else None

@t.inference_mode()
def preflight(a,q,mode):
    k=a.short;v=t.as_tensor(q[:2,:8])
    b,j,u,x=SPEC[a.tag]
    before=a.embed[b].clone()
    plain=a.embed[v].clone()
    try:
        a.embed[b,j]=x
        assert t.equal(a.embed[v],plain) and t.equal(a.embed[b],mode['patch'])
    finally:a.embed[b,j]=u
    edited=patched(a,v,k)
    candidate=augmented(a,v,{'patch':mode['patch']},'prepend')[0]
    diff=float((edited-candidate).abs().max())
    state=apply(a.embed[v],a.step,2)[:,:1]
    direct=apply(a.embed[v[:,:1]],a.step,2)
    err=float((state-direct).norm()/state.norm())
    # Explicit future-token check on the first seven inputs with an edited model.
    w=v.clone();w[:,-1]=34
    prefix=patched(a,w,k)[:,:-1]
    p=float((edited[:,:-1]-prefix).norm()/prefix.norm())
    assert t.equal(before,a.embed[b]) and max(p,err,diff)<.00025,(diff,err,p)
    print('preflight',a.tag,diff,err,p,flush=True)
    return dict(patch=diff,isolated=err,future=p)
def store(where,**values):
    with where.with_suffix('.tmp').open('wb') as file:np.savez_compressed(file,**values)
    where.with_suffix('.tmp').replace(where)

def natural(a,task,mode,mat,dest,tiny=False):
    if tiny:mat=mat[:1,:13]
    data=[];n,T=mat.shape
    tic=time.monotonic();S=4
    for j in range(0,n,S):
        ids=t.tensor(mat[j:j+S])
        pred={key:value[:,4:] for key,value in representations(a,ids[:,:-1],mode)}
        names,scores,_=measurements(a,ids[:,5:],pred,48 if a.tag=='ouro' else 96)
        if not data:policy=names
        assert names==policy
        data.append(scores.reshape(len(policy),len(ids),T-5,4))
        print('benchmark',task,j+len(ids),n,round(time.monotonic()-tic,2),flush=True)
    packet=np.concatenate(data,1)
    store(dest/(task+'.npz'),methods=policy,score=packet,signature=signature(mat))
    print(task,packet.shape,[(k,np.round(v.mean((0,1),dtype='d'),4).tolist()) for k,v in zip(policy,packet) if k in ['raw','patch','full','one','bos','lead']],flush=True)

def name_task(a,mode,contract,dest,tiny=False):
    row,targets,bank,codes=names(a.tok,contract['names']['parts'])
    marker=contract['names']['markers'][a.tag]
    assert marker['bank']==signature(bank) and marker['sequences']==stacked(row) and marker['targets']==signature(targets)
    if tiny:
        ix=[0,1,2,3,4,5]
        row=[row[j] for j in ix];targets=targets[ix];codes=[codes[j] for j in ix]
    lens=np.array(list(map(len,row)))
    order=np.argsort(lens,kind='stable')
    data=[];extra=[];S=24
    tic=time.monotonic()
    for j in range(0,len(order),S):
        ix=order[j:j+S]
        u=t.full((len(ix),int(max(lens[ix]))),17,dtype=t.long)
        for k,r in enumerate(ix):u[k,:len(row[r])]=t.as_tensor(row[r])
        q=t.arange(len(u));h=t.as_tensor(lens[ix])-1
        sources={key:v[q,h] for key,v in representations(a,u,mode,True)}
        keys,obs,plus=measurements(a,t.tensor(bank[targets[ix]]),sources,48,t.as_tensor(bank))
        if not data:methods=keys
        assert keys==methods
        data.append(obs);extra.append(plus)
        if j%(4*S)==0:print('names',j+len(ix),len(order),round(time.monotonic()-tic,2),flush=True)
    inv=np.argsort(order)
    obs=np.concatenate(data,1)[:,inv];plus=np.concatenate(extra,1)[:,inv]
    store(dest/'names.npz',methods=methods,score=obs,extra=plus,truth=targets,bank=bank,
        frame=[v[0] for v in codes],format=[v[1] for v in codes],length=lens,signature=marker['sequences'])
    print('names',obs.shape,flush=True)

@t.inference_mode()
def run(dest,tag,contract,tiny=False):
    tic=time.monotonic()
    t.set_num_threads(1 if tiny else 3)
    a=network(tag,dest)
    mode=treatments(a)
    print(tag,'ready',round(time.monotonic()-tic,1),flush=True)
    record={}
    for task in FILES:
        mat=regenerate(task,a.tok,tag,contract)
        if not record:record['check']=preflight(a,mat,mode)
        natural(a,task,mode,mat,dest,tiny)
        record[task]=True
        if tiny:break
    name_task(a,mode,contract,dest,tiny)
    record['names']=True
    record['elapsed']=time.monotonic()-tic
    record['spec']=SPEC[tag]
    (dest/'bp-done.json').write_text(json.dumps(record,indent=2))
    print('finished',tag,round(record['elapsed'],2),flush=True)
if __name__=='__main__':
    dest=Path('cache/bp-control');dest.mkdir(parents=True,exist_ok=True)
    run(dest,'muon',json.loads(Path('reports/native/axis/inputs.json').read_text()),True)
