"""Small forward-only experiment on linearly independent temporal profiles.
Run --freeze before --single or --text. All fits use isolated vocabulary IDs.
"""
from impulse_model import *
from impulse_pick import addresses,rms,score
from impulse_eval import scores,Full
ROOT=OUT/'pivots'
FIT_SEED=711043
HELD_SEED=712616
TEST_SEED=712617
def select(G):
    # Modified Gram-Schmidt in float64 on unedited time profiles.
    A=G.clone()
    width=min(A.shape[0],4)
    baseline=A.norm(dim=0)
    top=t.argsort(baseline,descending=True,stable=True)[:width].tolist()
    qr=[];volumes=[]
    for _ in range(width):
        norm=A.norm(dim=0)
        c=int(norm.argmax())
        size=float(norm[c])
        if size<=np.finfo(float).eps*float(baseline.max())*A.shape[1]:break
        v=A[:,c]/size
        A-=v[:,None]*(v@A)[None]
        qr.append(c);volumes.append(size)
    assert len(set(qr))==len(qr) and qr[0]==top[0] and len(qr)>0
    return {'qr':qr,'top':top},volumes

def signals(m,h):
    state,v,tape=m.single(h,m.L,trace=True)
    best=max(addresses(m,state,tape),key=lambda d:d['radial'])
    j,r=best['j'],best['row']
    b=m.blocks[j]
    h,x,a=(tape[key][m.a:m.k,j] for key in ('h','x','gate'))
    d=b['down'][:,r];w=b['up'][r]
    signal=x*a[:,:,r,None]
    G=signal.double().mean(1)*w.double()
    addresses_by_rule,qr_lengths=select(G)
    # Controls with maximum norm use exactly the same probe coefficients.
    alignment=F.linear(F.normalize(h,dim=-1),d[None]).squeeze(-1)
    records=[];edits=[]
    for c in sorted(set(sum(addresses_by_rule.values(),[]))):
        drive=signal[:,:,c]
        direction=-float(np.sign(float((drive*alignment).mean())))
        gain=float(rms(drive))*float(d.norm())
        assert gain>0 and direction
        for offset in range(min(m.k-m.a,4)):
            beta=m.r/(m.k-m.a-offset)
            change=direction*beta*best['speed']/gain
            after=bf(float(w[c])+change)
            assert math.isfinite(after)
            e=Edit(j,r,c,float(w[c]),after)
            if e in edits:continue
            edits.append(e)
            records.append(dict(index=len(edits)-1,**asdict(e),offset=offset,beta=beta,
                                gain=gain,direction=direction,speed=best['speed'],drive=change,
                                **{name:int(c in ix) for name,ix in addresses_by_rule.items()}))
    return v,G,addresses_by_rule,qr_lengths,records,edits

def output_space(m,u):
    pieces=u.unflatten(-1,(m.J,-1)).unbind(-2)
    result=[]
    for block,part in zip(m.blocks,pieces):
        if m.rep!=1:part=part.unflatten(-1,(-1,m.d)).repeat_interleave(m.rep,-2).flatten(-2)
        result.append(F.linear(part.contiguous(),block['o']))
    return t.cat(result,-1)

def measure(m,h,v,edits):
    losses=[]
    y=output_space(m,v)
    target=y[:,m.r:]
    den=(y[:,:m.k]-target).square().sum((-1,-2))
    assert (den>0).all()
    for start in range(0,len(edits),12):
        trial=edits[start:start+12]
        u=m.single(h,m.k,edits=trial)[1]
        a,b=score(m,u,v)
        z=output_space(m,u)
        o_err=(z-target).square().sum((-1,-2))/den
        losses.append(t.stack((o_err,a+b),dim=-1))
    out=t.cat(losses).double().numpy()
    assert out.shape==(len(edits),len(h),2) and np.isfinite(out).all()
    return out

@t.inference_mode()
def freeze(tag):
    m=Core(tag);dst=ROOT/tag;dst.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    ids=np.random.default_rng(FIT_SEED).choice(m.vmax,6,replace=False)
    h=m.enter(ids)
    v,G,columns,qr_lengths,records,edits=signals(m,h)
    np.save(dst/'profiles.npy',G.numpy())
    errors=measure(m,h,v,edits)
    np.save(dst/'fit.npy',errors)
    means=errors.mean(axis=1)
    for row,(o,q) in zip(records,means):row.update(O=o,V=q)
    write(records,dst/'trials.csv')
    chosen={}
    for rule in ('qr','top'):
        for method in ('O','V'):
            best=min((r for r in records if r[rule]),key=lambda r:r[method])
            chosen[rule+'_'+method]=best['index']
    data=dict(model=m.tag,pin=m.pin,L=m.L,k=m.k,a=m.a,ids=ids.tolist(),columns=columns,
              qr_lengths=qr_lengths,index=chosen,
              edits={name:asdict(edits[i]) for name,i in chosen.items()},
              raw={file:sha(dst/file) for file in ('profiles.npy','trials.csv','fit.npy')})
    dump(data,dst/'choice.json')
    print(tag,'columns',columns,'elapsed',round(time.perf_counter()-start,2),flush=True)
    for key,i in chosen.items():print(key,edits[i],means[i].round(5),flush=True)

def read_choice(tag):
    dst=ROOT/tag
    path=dst/'choice.json'
    assert sha(path)==json.loads((ROOT/'frozen.json').read_text())[tag]
    info=json.loads(path.read_text())
    for file,value in info['raw'].items():assert sha(dst/file)==value
    return info

@t.inference_mode()
def verify(tag):
    data=read_choice(tag);m=Core(tag);dst=ROOT/tag
    assert data['pin']==m.pin
    held=np.random.default_rng(HELD_SEED).choice(m.vmax,24,replace=False)
    assert not set(data['ids'])&set(held)
    h=m.enter(held);v=m.single(h,m.L)[1]
    with (dst/'trials.csv').open() as f:rows=list(csv.DictReader(f))
    edits=[Edit(*[int(row[k]) for k in ('j','row','col')],float(row['before']),float(row['after'])) for row in rows]
    arr=measure(m,h,v,edits)
    np.save(dst/'held.npy',arr)
    for key,i in data['index'].items():
        e=edits[i];assert asdict(e)==data['edits'][key]
        # Independent literal matrix change and restoration versus indexed update.
        m.apply(e);u=m.single(h,m.k)[1];m.apply(e,undo=True)
        a,b=score(m,u[None],v)
        y=output_space(m,v);target=y[:,m.r:]
        oe=(output_space(m,u)-target).square().sum((-1,-2))/(y[:,:m.k]-target).square().sum((-1,-2))
        one=t.stack((oe,(a+b)[0]),-1).numpy()
        np.testing.assert_allclose(one,arr[i],atol=2.e-5,rtol=2.e-5)
        print(tag,key,'held',arr[i].mean(0).round(5),'max discrepancy',abs(one-arr[i]).max(),flush=True)
    dump(dict(ids=held.tolist(),sha=sha(dst/'held.npy')),dst/'held.json')

def windows(m):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tkr=Tokenizer.from_file(str(m.root/'tokenizer.json'))
    file=BASE/'cache/w2-train.parquet'
    source=json.loads((OUT/m.tag/'eval.json').read_text())['source']
    assert sha(file)==source['wiki'] and sha(m.root/'tokenizer.json')==source['tokenizer']
    blocked={z['article'] for k in MODELS for z in json.loads((OUT/k/'eval.json').read_text())['source']['articles']}
    blocked|={z['article'] for z in json.loads((OUT/'equiv/articles.json').read_text())['articles']}
    blocked|={z['article'] for k in MODELS for z in json.loads((OUT/'delay'/(k+'-windows.json')).read_text())['articles']}
    pool=[];article=None
    for i,raw in enumerate(pq.read_table(file,columns=['text'],use_threads=False)['text'].to_pylist()):
        s=raw.strip()
        if not s:continue
        if s.startswith('=') and s.endswith('=') and s.count('=')==2:
            article=[i,[]];pool.append(article)
        if article:article[1].append(s+'\n')
    rng=np.random.default_rng(TEST_SEED);wiki=[];meta=[]
    for a in rng.permutation(len(pool)-100)+100:
        if a in blocked:continue
        row,parts=pool[a]
        ids=[]
        for s in parts:ids.extend(tkr.encode(s,add_special_tokens=False).ids)
        if len(ids)<48:continue
        start=int(rng.integers(len(ids)-47))
        meta.append(dict(article=int(a),row=row,offset=start,tokens=len(ids)))
        wiki.append(ids[start:start+48])
        if len(wiki)==16:break
    assert len({q['article'] for q in meta})==16
    return np.asarray(wiki,dtype='int64'),meta

@t.inference_mode()
def text_trial(tag):
    data=read_choice(tag)
    dest=ROOT/tag
    m=Full(tag);tic=time.perf_counter()
    assert data['pin']==m.pin
    cases={key:Edit(**z) for key,z in data['edits'].items()}
    cases['q']=Edit(**json.loads((OUT/tag/'once.json').read_text())['choice'])
    if tag=='muon':cases['known']=Edit(0,3051,762,float(m.blocks[0]['up'][3051,762]),-24.)
    u,meta=windows(m)
    dump(dict(articles=meta,ids=hashlib.sha256(u.astype('<i8').tobytes()).hexdigest(),
              cases={k:asdict(v) for k,v in cases.items()}),dest/'windows.json')
    out=[]
    for j in range(0,len(u),4):
        inp=u[j:j+4];h=m.enter(inp)
        baseline=m.roll(h,m.L)
        raw={'teacher':baseline[m.L],'ordinary':baseline[m.k]}
        shift=h.clone();shift[:,0]=m.single(h[:,0],m.r)[0][:,-1]
        raw['advance']=m.roll(shift,m.k)[-1]
        keys={}
        for name,e in cases.items():
            if e in keys:continue
            raw[name]=m.roll(h,m.k,e)[-1]
            keys[e]=name
        obs=scores(m,inp,raw)
        # Repeated edits give identical distributions. Re-use them explicitly.
        order=['teacher','ordinary','advance']+list(cases)
        index=[list(raw).index(key if key in raw else keys[cases[key]]) for key in order]
        out.append(obs[index])
        np.savez_compressed(dest/'text.npz',methods=order,scores=np.concatenate(out,1))
        print(tag,j+len(inp),round(time.perf_counter()-tic),np.round(obs.mean((1,2))[:,0],4),flush=True)

if __name__=='__main__':
    args=set(sys.argv[1:])
    if args in (set(),{'--freeze'}):
        for tag in MODELS:freeze(tag)
        dump({tag:sha(ROOT/tag/'choice.json') for tag in MODELS},ROOT/'frozen.json')
    if not args or '--single' in args:
        for tag in MODELS:verify(tag)
    if not args or '--text' in args:
        for tag in MODELS:text_trial(tag)
