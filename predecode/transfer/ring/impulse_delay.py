"""Delay-aware one-shot scaling from original single-token value histories."""
from impulse_weighted import *
from impulse_eval import Full,scores
DELAY=OUT/'delay'
def fit(m,tag):
    ids=np.random.default_rng(711043).choice(m.vmax,6,replace=False)
    h=m.enter(ids)
    state,v,tape=m.single(h,m.L,trace=True)
    # We select the address from the same raw trajectory; futures are read only for the scale.
    top=max(addresses(m,state,tape),key=lambda d:d['radial'])
    j,r=top['j'],top['row'];b=m.blocks[j]
    h,x,g=(tape[key][m.a:m.k,j] for key in ('h','x','gate'))
    d=b['down'][:,r];a=g[:,:,r,None]
    q=rms((a*x).mean(1),0)
    w=b['up'][r]
    Q=q*w.abs()
    align=F.linear(F.normalize(h,dim=-1),d[None]).squeeze(-1)
    C=t.arange(m.k-m.a)[:,None]+(t.arange(m.J)>j).long()[None]
    v=v.unflatten(-1,(m.J,-1)).double()
    weight=(v[:,m.a+m.r:]-v[:,m.a:m.k]).square().sum(-1).mean(0)
    fixed=m.r/(m.k-m.a)
    den=(weight*C.square()).sum()
    beta=m.r*float((weight*C).sum()/den) if den>0 else fixed
    assert beta>=fixed-1.e-10
    def select(c,coef,cap):
        drive=(a*x)[:,:,c]
        direction=-float(np.sign(float((drive*align).mean())))
        gain=float(rms(drive))*float(d.norm())
        scale=coef*top['speed']/gain if gain else 0.
        change=direction*(min(scale,top['cap']) if cap else scale)
        delta=bf(float(w[c])+change)
        assert np.isfinite(delta)
        return asdict(Edit(j,r,c,float(w[c]),delta))
    choices={k:select(int(arr.argmax()),coef,cap) for k,arr,coef,cap in (
        ('q',q,fixed,True),('q_delay',q,beta,True),('Q',Q,fixed,False),('Q_delay',Q,beta,False))}
    before=json.loads((OUT/tag/'weighted-choice.json').read_text())['proposal']
    for src,key in [('raw','q'),('weighted','Q')]:
        assert all(before[src][name]==val for name,val in choices[key].items())
    info=dict(model=m.tag,L=m.L,k=m.k,j=j,row=r,a=m.a,ids=ids.tolist(),pin=m.pin,old=fixed,beta=beta,
              ratio=beta/fixed,counts=C.tolist(),weight=weight.tolist(),choices=choices)
    dump(info,DELAY/(tag+'-choice.json'))
    print(tag,'beta',fixed,beta,choices,flush=True)

@t.inference_mode()
def freeze():
    DELAY.mkdir(exist_ok=True,parents=True)
    for tag in MODELS:fit(Core(tag),tag)
    dump({tag:sha(DELAY/(tag+'-choice.json')) for tag in MODELS},DELAY/'choices.json')

def windows(m):
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    tkr=Tokenizer.from_file(str(m.root/'tokenizer.json'))
    file=BASE/'cache/w2-train.parquet'
    source=json.loads((OUT/m.tag/'eval.json').read_text())['source']
    assert sha(file)==source['wiki'] and sha(m.root/'tokenizer.json')==source['tokenizer']
    excluded={z['article'] for k in MODELS for z in json.loads((OUT/k/'eval.json').read_text())['source']['articles']}
    excluded|={z['article'] for z in json.loads((OUT/'equiv/articles.json').read_text())['articles']}
    pool=[];article=None
    for i,raw in enumerate(pq.read_table(file,columns=['text'],use_threads=False)['text'].to_pylist()):
        s=raw.strip()
        if not s:continue
        if s.startswith('=') and s.endswith('=') and s.count('=')==2:
            article=[i,[]];pool.append(article)
        if article:article[1].append(s+'\n')
    rng=np.random.default_rng(711971);wiki=[];meta=[]
    for a in rng.permutation(len(pool)-100)+100:
        if a in excluded:continue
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
def test(tag):
    choice_path=DELAY/(tag+'-choice.json')
    assert sha(choice_path)==json.loads((DELAY/'choices.json').read_text())[tag]
    info=json.loads(choice_path.read_text())
    m=Full(tag);tic=time.perf_counter()
    assert info['pin']==m.pin
    u,meta=windows(m)
    cases={key:Edit(**z) for key,z in info['choices'].items()}
    if tag=='muon':cases['known']=Edit(0,3051,762,float(m.blocks[0]['up'][3051,762]),-24.)
    dump(dict(articles=meta,ids=hashlib.sha256(u.astype('<i8').tobytes()).hexdigest()),DELAY/(tag+'-windows.json'))
    out=[]
    for j in range(0,len(u),4):
        inp=u[j:j+4];h=m.enter(inp)
        baseline=m.roll(h,m.L)
        rows={'teacher':baseline[m.L],'ordinary':baseline[m.k]}
        shift=h.clone();shift[:,0]=m.single(h[:,0],m.r)[0][:,-1]
        rows['advance']=m.roll(shift,m.k)[-1]
        cache={}
        for name,e in cases.items():
            if e not in cache:cache[e]=m.roll(h,m.k,e)[-1]
            rows[name]=cache[e]
        obs=scores(m,inp,rows)
        out.append(obs)
        np.savez_compressed(DELAY/(tag+'.npz'),methods=list(rows),scores=np.concatenate(out,1))
        print(tag,j+len(inp),round(time.perf_counter()-tic),np.round(obs.mean((1,2))[:,0],4),flush=True)

if __name__=='__main__':
    if '--eval' not in sys.argv:freeze()
    if '--freeze' not in sys.argv:
        for tag in MODELS:test(tag)

