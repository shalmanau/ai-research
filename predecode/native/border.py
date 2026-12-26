"""BF. Contrast position, token identity and the initial run of repeated tokens."""
from knob_curve import dial
from knob_model import Llama,t,np,F,set_value,Path,time,json,sys,att
from external import corpus,rows,get,Tokenizer
import hashlib
STAGES=(2,3,5,7,8)
GROUPS=('train','news','storytest','lambada','noise')
METHODS=('raw','full_edit','zero','initial','rest','copy','teacher')
FIRST='model.layers.layers.0.'
OP=dial(-24.)

def sha_ids(u):
    return hashlib.sha256(np.asarray(u,'<i8').tobytes()).hexdigest()
def getseq(tag):
    if tag=='lambada':
        for j,r in enumerate(rows(tag)):yield j,r['text'].rsplit(' ',1)[0]
    else:yield from corpus(tag)
def prepare(tok,tag,quick=False):
    n=2 if quick else 512
    g=np.random.default_rng(763633+GROUPS.index(tag))
    meta=[]
    if tag=='noise':
        u=g.integers(0,128000,(2*n,32),dtype=np.int64)
    else:
        samples=[];seen=set()
        for i,s in getseq(tag):
            if (tag=='train' and i<4000) or (tag=='news' and i<1280) or (tag=='storytest' and i<4000):continue
            ids=tok.encode(s,add_special_tokens=False).ids
            if len(ids)<32 or (len(ids)==32 and len(samples)>=n):continue
            start=0 if len(samples)<n else int(g.integers(1,len(ids)-32+1))
            a=ids[start:start+32];h=sha_ids(a)
            if h in seen:continue
            samples.append(a);meta.append([i,start]);seen.add(h)
            if len(samples)==2*n:break
        u=np.asarray(samples,dtype=np.int64)
    assert u.shape==(2*n,32),(tag,u.shape)
    return u,dict(origin=meta,sha=sha_ids(u))
def cases(u):
    g=u[:,0]
    alt=np.where(u[:,1]==g,(g+1)%128000,u[:,1])
    out=[]
    for n,interrupted in [(1,False),(2,False),(4,False),(8,False),(4,True),(8,True)]:
        a=u.copy()
        a[:,:n]=g[:,None]
        # Make the end of the run explicit only if the original token happened to match.
        a[:,n]=np.where(a[:,n]==g,alt,a[:,n])
        if interrupted:a[:,1]=alt
        a[:,12]=g
        assert np.all(a[:,13:]==u[:,13:])
        assert np.all(np.cumprod(a==g[:,None],1).sum(1)==(1 if interrupted else n))
        out.append(a)
    return np.stack(out),['one','two','four','eight','break4','break8']

def custom(m,h,mask=None,edited=False,inspect=False):
    """If edited, the current weight matrix already contains the physical one-element change."""
    assert not (mask is not None and edited)
    record=None
    for j in ('0','1'):
        s='model.layers.layers.'+j+'.'
        v=m.norm(h,s+'input_layernorm')
        o=att(*(m.linear(v,s+'self_attn.'+q+'_proj') for q in 'qkv'),m.cs,m.sn,m.d)
        x=h+m.linear(o,s+'self_attn.o_proj')
        y=m.norm(x,s+'post_attention_layernorm')
        g=m.linear(y,s+'mlp.gate_proj')
        up=m.linear(y,s+'mlp.up_proj')
        an=F.silu(g)
        if j=='0' and mask is not None:
            up[...,3051].add_(y[...,762]*OP.delta*mask)
        h=x+m.linear(an*up,s+'mlp.down_proj')
        if j=='0' and inspect:
            assert mask is None
            delta=OP.delta*y[...,762]*an[...,3051]
            d=m.w[s+'mlp.down_proj.weight'][:,3051]
            old=h-delta[...,None]*d if edited else h
            rel=delta.abs()*d.norm()/old.norm(dim=-1).clamp(min=1e-10)
            record=t.stack([g[...,3051],rel],-1)
    return h,record

def basic(m,x,tweak):
    if tweak:set_value(m,OP)
    save=[]
    try:
        h=x
        for i in range(1,9):
            h,r=custom(m,h,edited=tweak,inspect=i in STAGES)
            if r is not None:save.append(r)
        a=h
        if not tweak:
            for j in (8,9):h=m.step(h,None,j)
        return a,h,t.stack(save,1)
    finally:
        if tweak:set_value(m,OP,True)
def controlled(m,x,mask):
    h=x
    for i in range(1,9):h,_=custom(m,h,mask=mask)
    return h
def indicators(u):
    eq=u==u[:,:1]
    run=t.cumprod(eq.long(),1).bool()
    first=t.zeros_like(eq);first[:,0]=True
    return first,run,~run,eq&~run
def read(m,u,bank):
    # Seven rows, two references. Always exactly the same true prefix.
    target=u[:,17:].flatten()
    heads=[m.exit(h[:,16:-1]).flatten(0,1) for h in bank]
    out=[]
    for start in range(0,len(target),64):
        y=target[start:start+64,None]
        def ll(k):
            return m.unembed(heads[k][start:start+64]).log_softmax(-1)
        full=ll(1);teacher=ll(-1)
        p=full.exp();q=teacher.exp()
        ff=full.argmax(1);tt=teacher.argmax(1)
        values=[]
        for i,h in enumerate(heads):
            r=ll(i);a=r.argmax(1)
            values.append(t.stack([a==ff,a==tt,a==y[:,0],-r.gather(1,y)[:,0],
                        (p*(full-r)).sum(1),(q*(teacher-r)).sum(1)],-1))
        out.append(t.stack(values))
    z=t.cat(out,1).view(len(heads),len(u),15,6)
    return z.permute(1,0,2,3).contiguous()
def run_part(m,a,part,quick=False):
    u=t.as_tensor(a,device=m.dev)
    x,_=m.enter(u)
    original,full,r0=basic(m,x,False)
    edit,_,r1=basic(m,x,True)
    R=t.stack([r0,r1],1)
    assert t.isfinite(R).all()
    if not part:return R.cpu().numpy(),None
    paths=[controlled(m,x,q) for q in indicators(u)]
    if quick:
        err=lambda A,B:float(t.linalg.vector_norm(A-B)/t.linalg.vector_norm(A))
        err0=err(original,controlled(m,x,t.zeros_like(u).bool()))
        err1=err(edit,controlled(m,x,t.ones_like(u).bool()))
        z,_=m.trajectory(u,10)
        check=err(z[-1],full)
        print('implementation',err0,err1,check,flush=True)
        assert err0<1.e-6 and err1<3.e-5 and check<1.e-6
    stats=read(m,u,[original,edit,*paths,full])
    assert stats.shape==(len(a),7,15,6) and t.isfinite(stats).all()
    return R.cpu().numpy(),stats.cpu().numpy()

def targets(tok,quick):
    brief={}
    data={}
    for tag in GROUPS:
        u,manifest=prepare(tok,tag,quick)
        i=np.r_[0:1,2:3] if quick else np.r_[0:16,512:528]
        source=u[i]
        p,conditions=cases(source)
        manifest['modified']=sha_ids(p)
        print(tag,manifest['sha'],manifest['modified'],flush=True)
        brief[tag]=manifest;data[tag]=(u,p,conditions)
    return brief,data
def bits(a):
    mask=a==a[...,:1]
    run=np.cumprod(mask,-1)
    return np.packbits(mask,-1),run.sum(-1).astype(np.int8)
@t.inference_mode()
def run(dest,dev='cpu',quick=False):
    m=Llama(dev)
    t0=time.monotonic();B=4 if quick else 24
    brief,data=targets(m.tok,quick)
    if not quick and Path('signals/border.json').exists():
        assert json.load(open('signals/border.json'))==brief
    (dest/'sources.json').write_text(json.dumps(brief))
    for tag,(u,p,conditions) in data.items():
        R=[];T=[];Q=[]
        if quick and tag!='train':continue
        print('begin',tag,round(time.monotonic()-t0,1),flush=True)
        for i in range(0,len(u),B):
            r,_=run_part(m,u[i:i+B],False)
            R.append(r)
            if (i//B)%6==0:print('raw',tag,i+len(r),round(time.monotonic()-t0,1),flush=True)
        hits,width=bits(u)
        np.savez_compressed(dest/(tag+'.npz'),profiles=np.concatenate(R),repeat=hits,width=width,stages=STAGES)
        if tag=='noise':continue
        flat=p.reshape(-1,32)
        for i in range(0,len(flat),B):
            r,z=run_part(m,flat[i:i+B],True,quick and i==0)
            T.append(r);Q.append(z)
            print('perturb',tag,i+len(r),round(time.monotonic()-t0,1),flush=True)
        profiles=np.concatenate(T).reshape(*p.shape[:2],2,len(STAGES),32,2)
        stats=np.concatenate(Q).reshape(*p.shape[:2],len(METHODS),15,6)
        hits,width=bits(p)
        np.savez_compressed(dest/(tag+'-changes.npz'),profiles=profiles,stats=stats,conditions=conditions,
                 repeat=hits,width=width,stages=STAGES,methods=METHODS)
if __name__=='__main__':
    t.set_num_threads(1)
    if 'sources' in sys.argv:
        tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
        brief,_=targets(tok,False)
        Path('reports/native/marker/border.json').write_text(json.dumps(brief,sort_keys=True))
    else:
        d=Path('reports/native/border-smoke');d.mkdir(exist_ok=True,parents=True)
        run(d,quick=True)
