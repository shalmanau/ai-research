"""Cross-model test of single scalar edits with fixed compute and causal control arms."""
from multidial import *
from texts import corpus
from timegrid import readout
from scheduler_controls import early,taps
def digest(u):return hashlib.sha256(np.asarray(u,'<i8').tobytes()).hexdigest()
def documents(m,tag,n=16,T=128):
    # Disjoint groups of rows, fresh deterministic selection. One article per WikiText group.
    timed=[]
    if tag=='news':
        titles={i:[s] for i,s in corpus(tag) if i>=4000}
        for j in range(4000,7400,16):
            parts=[s for i in range(j,j+16) for s in titles.get(i,())]
            timed.append((j,''.join(parts)))
    else:
        scope={};start=-1
        for i,s in corpus(tag):
            if s.strip().startswith('=') and s.strip().endswith('=') and s.count('=')==2:start=i
            if start>=0:scope.setdefault(start,[]).append(s)
        timed=[(i,''.join(v)) for i,v in scope.items()]
    rng=np.random.default_rng(74471 if tag=='news' else 278861)
    samples=[];meta=[];used=set()
    for j in rng.permutation(len(timed)):
        idx,s=timed[j]
        seq=m.tok.encode(s,add_special_tokens=False).ids
        if len(seq)<T:continue
        pos=int(rng.integers(len(seq)-T+1));window=seq[pos:pos+T];h=digest(window)
        if h in used:continue
        samples.append(window)
        used.add(h);meta.append([idx,pos,len(seq)])
        if len(samples)==n:break
    u=np.array(samples,dtype=np.int64)
    assert u.shape==(n,T) and len({p[0] for p in meta})==n
    return u,dict(origin=meta,sha=digest(u))
def extra(m,dial):
    if dial==NONE:return NONE,NONE
    w=array(m,dial.key)
    rng=np.random.default_rng(482274)
    r,c=map(int,[rng.integers(d) for d in w.shape])
    assert (r,c)!=(dial.r,dial.c)
    v=float(w[r,c]);q=Tweak(dial.key,r,c,v,cast(v+dial.delta))
    return q,Tweak(*dial.loc,dial.w,cast(dial.w-dial.delta))
def evaluation(m,u,plan):
    z,_=m.trajectory(u);k=budget(m);l=m.L
    goal=m.exit(z[-1])
    out={'full':goal,'raw':m.exit(z[k])}
    out['leading']=m.exit(early(m,z[0],k))
    out['repeat']=m.exit(z[k]+(l-k)*(z[k]-z[k-1]))
    out['hcd']=m.exit(z[k]+.75*(z[k]-z[1]))
    out['zcd']=out['raw']+.75*(out['raw']-m.exit(z[1]))
    out['taps']=m.exit(taps(m,z[0],k))
    h=z[0]
    for i in range(k):
        p=m.step(h,None,i)
        h=h+(l/k)*(p-h)
    out['proportional']=m.exit(h)
    trust=plan['dial']
    for pos in ('first','rest'):
        with changes(m,[trust],pos):out[pos]=m.exit(path(m,z[0],k)[-1])
    sham,mirror=extra(m,trust)
    cache={NONE:out['raw']}
    for key,v in {**plan,'sham':sham,'mirror':mirror}.items():
        if v not in cache:
            with assign(m,v):cache[v]=m.exit(path(m,z[0],k)[-1])
        out[key]=cache[v]
    with changes(m,[trust]):approx=m.exit(path(m,z[0],k)[-1])
    rel=float((approx-out['dial']).norm()/out['dial'].norm())
    assert rel<.001,rel
    scored=readout(m,goal,u,t.stack(list(out.values())))
    assert np.isfinite(scored).all()
    return list(out),scored,rel

@t.no_grad()
def text_test(m,plan,dest,quick=False):
    then=time.perf_counter();meta={}
    batch=1 if quick else 4
    meta['sham'],meta['mirror']=(q.asdict() for q in extra(m,plan['dial']))
    for tag in (['test'] if quick else ['test','news']):
        x,meta[tag]=documents(m,tag,n=1 if quick else 16,T=12 if quick else 128)
        st=[];err=[]
        for i in range(0,len(x),batch):
            keys,s,r=evaluation(m,t.as_tensor(x[i:i+batch],device=m.dev),plan)
            if i==0:methods=keys
            assert keys==methods
            st.append(s);err.append(r)
        z=np.concatenate(st,1)
        np.savez_compressed(dest/(tag+'.npz'),methods=methods,stats=z,rel=err)
        top=z.mean((1,2),dtype='d')
        print(m.tag,tag,round(time.perf_counter()-then,2),[(methods[k],round(float(top[k,3]),4)) for k in (1,2,10,11,12)],flush=True)
    serialize(dest/'input.json',meta)
def run(out,tags,dev='cpu',quick=False):
    out=Path(out)
    start=time.perf_counter()
    for tag in tags:
        if tag in LEE:repo=SOURCES[tag][0];file='model.safetensors'
        else:repo,_,_,file=REVISIONS[tag]
        source=Path('cache/native')/repo.split('/')[-1]/file
        new=not source.exists()
        m=getmodel(tag,dev)
        dest=out/tag;dest.mkdir(parents=True,exist_ok=True)
        print('loaded',tag,m.lead,m.core,m.L,m.tail,round(time.perf_counter()-start,2),flush=True)
        plan=select(m,dest,quick)
        test(m,plan);text_test(m,plan,dest,quick)
        del m;gc.collect()
        if 'cuda' in dev:t.cuda.empty_cache()
        if new and os.getenv('PURGE_TEMP')=='1':source.unlink()
        print('finish',tag,round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    run('reports/native/bg-quick',[sys.argv[1]],quick=True)
