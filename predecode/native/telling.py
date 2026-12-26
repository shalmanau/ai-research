"""What distribution over whole generated passages can be retained? See protocol BH."""
from pathlib import Path
import numpy as np,torch as t,json,time,sys,contextlib,hashlib,csv
from llama import Llama
from texts import corpus,get,Tokenizer
from infer import Runtime,fromfile
from scheduler_controls import early
SETS=['test','news','storytest']
LABELS=('replay','raw9','raw8','raw7','lead8','lead7','calibrated','az8','feedback8')
def dsha(x):
    return hashlib.sha256(np.asarray(x,'<i8').tobytes()).hexdigest()
def get_prompts(tok,tag,short=False):
    g=438093+SETS.index(tag)
    rng=np.random.default_rng(g)
    groups={}
    key=-1
    for i,s in corpus(tag):
        if tag=='news':
            if i<256:continue
            key=i//8
        elif tag=='test':
            if s.strip().startswith('=') and s.strip().endswith('=') and s.count('=')==2:key=i
            if key<0:continue
        else:key=i
        groups.setdefault(key,[]).append(s)
    N=1 if short else 48;T=9 if short else 96
    idx=[];seen=set();rows=[];ids=list(groups)
    for j in rng.permutation(len(ids)):
        n=ids[j];s=''.join(groups[n])
        u=tok.encode(s,add_special_tokens=False).ids
        if len(u)<T:continue
        i=int(rng.integers(len(u)-T+1));view=u[i:i+T]
        h=dsha(view)
        if h in seen:continue
        seen.add(h)
        idx.append([n,i,len(u)]);rows.append(view)
        if len(rows)>=N:break
    u=np.array(rows,dtype='int64')
    assert u.shape==(N,T) and len({r[0] for r in idx})==N
    return u,dict(origin=idx,sha=dsha(u))
def manifest(short=False):
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    out={}
    for tag in SETS:
        _,out[tag]=get_prompts(tok,tag,short)
        print(tag,out[tag]['sha'],flush=True)
    return out
@contextlib.contextmanager
def value(m,v):
    # The tiny network is for tests only. A real network must match the pinned original.
    w=m.w['model.layers.layers.0.mlp.up_proj.weight']
    idx=(3051,762) if m.D==1536 else (0,0)
    old=float(w[idx])
    if m.D==1536:assert old==.49609375
    if v is not None:w[idx]=v
    try:yield
    finally:
        w[idx]=old
        assert float(w[idx])==old
def stamp(m):
    if str(m.dev).startswith('cuda'):t.cuda.synchronize(m.dev)
    return time.perf_counter_ns()
def hot(x):return np.asarray(x.cpu())
@t.no_grad()
def generate(m,u,U):
    B,T=u.shape;A,H=U.shape[1:];R=A+1
    assert len(U)==B and R>1 and 0.<=float(U.min()) and float(U.max())<1.
    v=Runtime(m).allocate(B,T+H-1)
    start=stamp(m)
    cur=v.consume(u)[:,-1].repeat_interleave(R,0)
    prefill=stamp(m)
    v.cache=v.cache.repeat_interleave(R,3)
    outs=[];features=[];logps=[];probabilities=[]
    for i in range(H):
        features.append(cur)
        scores=m.unembed(cur).view(B,R,-1)
        p=scores.double().softmax(-1)
        cdf=p[:,1:].cumsum(-1).contiguous()
        cdf[:,:,-1]=1.
        inp=U[:,:,i].unsqueeze(-1).contiguous()
        sampled=t.searchsorted(cdf,inp,right=True)
        a=t.cat([scores[:,:1].argmax(-1,keepdim=True),sampled],1)
        outs.append(a.squeeze(-1))
        logps.append(p.gather(-1,a).squeeze(-1).log())
        delta=(cdf.gather(-1,sampled).squeeze(-1)-U[:,:,i])
        probabilities.append(delta)
        if i+1<H:cur=v.consume(a.reshape(B*R,1))[:,0]
    duration=stamp(m)
    z=t.stack(features,1)
    picked=t.stack(outs,-1);logp=t.stack(logps,-1)
    span=t.stack(probabilities,-1)
    assert t.all(span>=0) and t.all(span-logp[:,1:].exp()<=2.e-12)
    speed=dict(prompt_ns=prefill-start,roll_ns=duration-prefill,kv_bytes=v.cache_bytes(),batch=B,paths=B*R,
               steps=H,input=T,head=len(m.head),draws=A,sample_software='inverse-cdf-fp64')
    return picked,z,logp,speed

@t.no_grad()
def replay(m,seq,start,table):
    z,_=m.trajectory(seq,m.L)
    out={}
    def add(key,a,exited=False):
        h=a if exited else m.exit(a)
        out[key]=h[:,start:].contiguous()
    for k in (10,9,8,7):add('replay' if k==10 else 'raw'+str(k),z[k])
    for k in (8,7):add('lead'+str(k),early(m,z[0],k))
    v=Runtime(m,table).allocate(*seq.shape)
    add('calibrated',v.consume(seq),True)
    del v
    for key,w in [('az8',-24.),('feedback8',-19.375)]:
        with value(m,w):
            h=z[0]
            for i in range(8):h=m.step(h,None,i)
            add(key,h)
    assert tuple(out)==LABELS
    return out

@t.no_grad()
def score(m,selected,P,bank,logpred,chunk=32):
    b,r,h=selected.shape;N=b*r*h
    assert P.shape==(b*r,h,m.D)
    ref=P.reshape(-1,m.D)
    fit={}
    for name in LABELS:
        y=bank[name]
        assert y.shape==P.shape and t.isfinite(y).all()
        fit[name]=y.view(-1,m.D)
    target=selected.view(-1,1)
    ret=t.empty((len(LABELS),N,6),device=m.dev,dtype=t.float32)
    highest=0.
    for i in range(0,N,chunk):
        p=m.unembed(ref[i:i+chunk]).log_softmax(-1)
        prob=p.exp();id=target[i:i+chunk]
        logp=p.gather(-1,id)[:,0]
        highest=max(highest,float((logp.double()-logpred.flatten()[i:i+chunk]).abs().max()))
        top=p.argmax(-1)
        # Repeated head extraction with different batch shapes is allowed to change roundoff.
        for j,key in enumerate(LABELS):
            q=m.unembed(fit[key][i:i+chunk]).log_softmax(-1)
            logq=q.gather(-1,id)[:,0];best=q.argmax(-1)
            one=t.minimum(prob,q.exp()).sum(-1)
            ret[j,i:i+chunk]=t.stack([logp,logq,(prob*(p-q)).sum(-1),one,top==best,best==id[:,0]],-1)
    assert t.isfinite(ret).all() and highest<.003,highest
    error=float((fit['replay']-ref).norm()/ref.norm())
    assert error<.002,(error,highest)
    return hot(ret.view(len(LABELS),b,r,h,6)),dict(log_error=highest,replay_rel_error=error)

@t.inference_mode()
def measure(m,u,draws,table,block=4,short=False):
    b,T=u.shape;h=draws.shape[-1]
    answers,ref,lp,speed=generate(m,u,draws)
    stream=t.cat([u.repeat_interleave(answers.size(1),0),answers[:,:,:-1].reshape(b*answers.size(1),h-1)],1)
    groups={}
    for seq in stream.split(block):
        values=replay(m,seq,T-1,table)
        for tag,V in values.items():groups.setdefault(tag,[]).append(V)
    bank={k:t.cat(v,0) for k,v in groups.items()}
    y,check=score(m,answers,ref,bank,lp,chunk=(3 if short else 64))
    assert y.shape==(9,b,draws.size(1)+1,h,6)
    return hot(answers),hot(lp),y,{**speed,**check}

def random_values(n,a,h,j):
    return np.random.default_rng(763419+j).random((n,a,h),dtype=np.float64)
@t.inference_mode()
def run(dest,dev='cpu',short=False):
    m=Llama(dev);T=time.perf_counter();dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    table=fromfile('signals/noise24.npz' if not short else 'reports/native/schedule/8-noise-separate-24.npz')
    meta={} if short else json.load(open('signals/sources.json'))
    for j,key in enumerate(SETS[:1] if short else SETS):
        X,record=get_prompts(m.tok,key,short)
        if not short:assert record==meta[key]
        a,h,b=(1,3,1) if short else (4,32,8)
        draws=random_values(len(X),a,h,j)
        chunks=[];probs=[];metrics=[];times=[]
        for start in range(0,len(X),b):
            sel=slice(start,start+b)
            y,lp,s,bench=measure(m,t.as_tensor(X[sel],device=dev),t.as_tensor(draws[sel],device=dev),table,short=short)
            chunks.append(y);probs.append(lp);metrics.append(s)
            times.append(dict(start=start,**bench))
            np.savez_compressed(dest/(key+'.npz'),ids=np.concatenate(chunks),logp=np.concatenate(probs),
                                stats=np.concatenate(metrics,1),methods=LABELS)
            (dest/(key+'.json')).write_text(json.dumps(dict(source=record,run=times),indent=2))
            print(key,start+b,len(X),bench['log_error'],bench['replay_rel_error'],round(time.perf_counter()-T,2),flush=True)
def unit():
    from test_cache import tiny
    t.manual_seed(14344);m=tiny()
    table=np.random.default_rng(331499).uniform(.82,1.22,(8,4,2))
    uu=t.randint(103,(4,15))
    slides=t.as_tensor(random_values(4,4,8,0))
    y,lp,s,bench=measure(m,uu,slides,table,block=4,short=True)
    assert np.abs(s[0,...,0]-s[0,...,1]).max()<.0001 and (s[0,:,:, :,4]==1).all()
    assert (s[0,:,0,:,5]==1).all()
    for j in range(len(uu)):
        v=Runtime(m)
        same=v.generate(uu[j:j+1],8)
        assert np.array_equal(same[0].numpy(),y[j,0])
        x,p,mets,timers=measure(m,uu[j:j+1],slides[j:j+1],table,block=1,short=True)
        assert np.array_equal(x[0],y[j]) and np.abs(mets[:,0]-s[:,j]).max()<.0003
    print('independent draws, chunk sizes, cache replay and greedy generation passed',s.shape,bench,flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    if 'sources' in sys.argv:
        p=Path('reports/native/generate');p.mkdir(exist_ok=True,parents=True)
        (p/'sources.json').write_text(json.dumps(manifest(),indent=2))
    elif 'quick' in sys.argv:run(Path('reports/native/generate-quick'),short=True)
    else:unit()
