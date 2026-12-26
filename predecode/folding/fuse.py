"""Write a missing residual into output matrices of a surviving transformer.

The fully folded model executes only ordinary layers of the original shape.
Nothing here trains on an answer, a logit, a loss gradient, or a test sample.
"""
from methods import *
import dual
from contextlib import contextmanager
@dataclass(frozen=True)
class Recipe:
    source:str='up' # up, down, attention, joint (sequential attention then MLP)
    pathway:str='chain' # independent, chain, delta, partial, shift
    ridge:float=.05
    delete:int=0 # local teacher outputs withheld per prediction, no change at inference
    bias:bool=False
    attention:float=.5
    def key(self):
        return f'{self.source}-{self.pathway}-{self.ridge:g}-{self.delete}-{int(self.bias)}-{self.attention:g}'
def names(i):return f'layers.{i}.self_attn.o_proj',f'layers.{i}.mlp.down_proj'
def mlp(m,z,i):
    a=f'layers.{i}.'
    x=m.norm(z,a+'post_attention_layernorm').to(m.E.dtype)
    u=F.silu(F.linear(x,m.w[a+'mlp.gate_proj.weight']))*F.linear(x,m.w[a+'mlp.up_proj.weight'])
    n=names(i)[1]
    f=F.linear(u,m.w[n+'.weight'],m.w.get(n+'.bias'))
    return u.float(),f.float()
def heads(m,x,i):
    a=f'layers.{i}.';n=a+'self_attn.'
    B,T,D=x.shape;dtype=m.E.dtype
    z=m.norm(x,a+'input_layernorm').to(dtype)
    def proj(name):
        key=n+name+'_proj'
        w=F.linear(z,m.w[key+'.weight'],m.w.get(key+'.bias'))
        w=w.view(B,T,-1,m.d).transpose(1,2)
        if name=='v':return w
        if m.hasq:w=m.norm(w,n+name+'_norm').to(dtype)
        l,r=w.chunk(2,-1)
        return w*m.cs[:T]+t.cat([-r,l],-1)*m.sn[:T]
    q,k,v=map(proj,('q','k','v'))
    u=m.H//m.K
    att=F.scaled_dot_product_attention(q,k.repeat_interleave(u,1),v.repeat_interleave(u,1),is_causal=True)
    b=att.transpose(1,2).reshape(B,T,m.H*m.d)
    h=F.linear(b,m.w[n+'o_proj.weight'],m.w.get(n+'o_proj.bias'))
    return b.float(),x+h.float()
def packed(f,m,x,i,bs):
    batches=[f(m,u,i) for u in x.split(bs)]
    return tuple(t.cat(values) for values in zip(*batches))
def actual(m,x,i,bs):
    return t.cat([block(m,u,i) for u in x.split(bs)])
def adjust(z,d,cfg):
    return dual.gram_fit(z,d,cfg.ridge,cfg.delete,cfg.bias)
def bundle(m,n,patches,via=None):
    W=m.w[n+'.weight']
    A=patches['w'].T
    if via is not None:A=A@via.float()
    assert A.shape==W.shape
    # Inference executes exactly one linear call with the original input/output dimensions.
    z={n+'.weight':(W.float()+A).to(W.dtype)}
    if 'b' in patches:z[n+'.bias']=(patches['b']+m.w.get(n+'.bias',0.)).to(W.dtype)
    return z
@contextmanager
def install(m,rewrite):
    old={key:m.w.get(key) for key in rewrite}
    try:
        m.w.update(rewrite)
        yield m
    finally:
        for key,val in old.items():
            if val is None:m.w.pop(key)
            else:m.w[key]=val
@t.inference_mode()
def learnfold(m,root,skip,cfg,n,bs=8,verify=False):
    # A previous layer is required for every removal. Consecutive removals use R's span variant instead.
    assert min(skip)>0 and all(b>a+1 for a,b in zip(skip,skip[1:]))
    assert cfg.source in ['up','down','joint','attention']
    assert cfg.pathway in ['independent','chain','delta','partial','shift']
    patches={};reports=[]
    get=lambda i:load(root,i,n,m.dev)
    start=time.monotonic()
    stop=0
    for loop,j in enumerate(skip):
        i=j-1;an,fn=names(i)
        if loop==0 or cfg.pathway=='independent':
            x=get(i)
        else:
            assert stop<=i
            for b in range(stop,i):x=actual(m,x,b,bs)
        goal=get(j+1)
        a,z=packed(heads,m,x,i,bs)
        if cfg.pathway in ('shift','partial') or cfg.source in ('joint','attention'):
            _,m0=packed(mlp,m,z,i,bs)
            original=z+m0
        if cfg.pathway=='shift':target=actual(m,original,j,bs)
        elif cfg.pathway=='partial':target=.5*(actual(m,original,j,bs)+goal)
        elif cfg.pathway=='delta':
            if cfg.source not in ('joint','attention'):
                _,m0=packed(mlp,m,z,i,bs)
                original=z+m0
            target=original+(goal-get(j))
        else:target=goal
        if cfg.source in ('joint','attention'):
            # Fold a part of the end-to-end residual into attention, recompute the MLP on the changed input.
            aproj,correction=adjust(a,(target-original)*cfg.attention,cfg)
            patches.update(bundle(m,an,aproj))
            z=z+correction
        u,f=packed(mlp,m,z,i,bs)
        y=z+f
        if cfg.source!='attention':
            if cfg.source=='down':
                feat=f;via=m.w[fn+'.weight']
                assert fn+'.bias' not in m.w
            else:
                feat=u;via=None
            w,r=adjust(feat,target-y,cfg)
            patches.update(bundle(m,fn,w,via))
            carried=y+r
            train=y+dual.apply(feat,w)
        else:train=carried=y
        err=None
        if verify:
            # At inference the MLP always sees the full-sample attention patch.
            q0=x[:min(bs,len(x))]
            if cfg.source in ('joint','attention'):
                b,z0=heads(m,q0,i)
                z0=z0+dual.apply(b,aproj)
                ux,fx=mlp(m,z0,i)
                explicit=z0+fx
                if cfg.source=='joint':explicit+=dual.apply(ux,w)
            else:explicit=train[:len(q0)]
            with install(m,patches):native=block(m,q0,i)
            err=normdist(native,explicit)
            assert err<(2.e-5 if m.E.dtype==t.float32 else .005),err
        reports.append(dict(removed=j,replaced=i,relative_before=calc(y,goal),
                 within=calc(train,goal),carried=calc(carried,goal),relative_verify=err))
        x=carried
        stop=j+1
    return patches,reports
def costs(m,skip,patches):
    orig=sum(z.numel() for z in m.w.values())
    removed=sum(z.numel() for k,z in m.w.items() if k.startswith(tuple(f'layers.{s}.' for s in skip)))
    extra=sum(z.numel() for k,z in patches.items() if k not in m.w)
    return dict(blocks=m.L-len(skip),weights=orig,remaining=orig-removed+extra,removed=removed,additional=extra,
        block_mac_ratio=(m.L-len(skip))/m.L,kv_ratio=(m.L-len(skip))/m.L)
@t.inference_mode()
def lab(out,tag,calsize,ncal,query,skip,specs,m=None,bs=8,off=0,verify=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if not m:
        reader.dtype=t.float32
        m=reader.Decoder(tag,'cuda' if t.cuda.is_available() else 'cpu')
    q=storage(tag,'wiki',calsize,off)
    keys=sorted({k+r for k in skip for r in (-1,0,1)})
    if not (q/'inputs.sha256').exists() or any(not (q/f'{i}.npy').exists() for i in keys):
        q=trace(m,'wiki',calsize,off,bs=bs,keep=keys)
    assert ncal<=calsize
    precomp={};t0=time.monotonic();table_rows=[];int_rows=[]
    for split,nt in query:
        ids=encoded(m,split,nt)
        pre=prefix(m,ids,skip[0]-1,bs=bs)
        gold=predict(m,ids,skip,Spec('native'),{},bs=bs,start=pre)
        precomp[split]=(ids,pre,gold)
        print(tag,split,nt,'checksum',hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),round(time.monotonic()-t0,1),flush=True)
    for cfg in specs:
        sync(m);started=time.monotonic()
        patches,details=learnfold(m,q,skip,cfg,ncal,bs=bs,verify=verify)
        sync(m);cost=time.monotonic()-started
        for split,(ids,pre,gold) in precomp.items():
            tic=time.monotonic()
            with install(m,patches):
                y=predict(m,ids,skip,Spec('delete'),{},bs=bs,start=pre)
            sync(m);tim=time.monotonic()-tic
            assert t.isfinite(y).all(),cfg
            r=compare(m,y,gold,ids)
            R=r['predicted']
            assert np.isfinite(R).all()
            a,b,c,d=R.astype('d').mean((0,1))
            measure=dict(model=tag,skip='.'.join(map(str,skip)),ncal=ncal,off=off,split=split,positions=R.shape[0]*R.shape[1],key=cfg.key(),
                   **asdict(cfg),agree=100*a,accuracy=100*b,nll=c,kl=d,ppl=np.exp(c),**costs(m,skip,patches),learn_s=cost,suffix_s=tim)
            np.savez_compressed(out/(split+'-'+cfg.key()+'.npz'),**r)
            table_rows.append(measure);table(out/'summary.csv',table_rows)
            print(tag,split,cfg.key(),'nll/ppl/acc/kl',np.round([c,np.exp(c),100*b,d],5).tolist(),'cal',round(cost,1),'suffix',round(tim,1),'total',round(time.monotonic()-t0,1),flush=True)
        for rec in details:int_rows.append(dict(model=tag,spec=cfg.key(),**rec))
        if int_rows:table(out/'depth.csv',int_rows)
        del patches;gc.collect()
    return table_rows
def development():
    return [Recipe('down','independent',0.),Recipe('down','chain',.05),Recipe('down','chain',.05,128),Recipe('up','independent'),
            Recipe(),Recipe(delete=1),Recipe(delete=128),Recipe('up','chain',.3,128),Recipe('up','partial',.05,128),Recipe('joint','chain',.05,128)]
if __name__=='__main__':
    small='SMOKE' in os.environ
    if small:
        lab('reports/fold/verify','raw',48,2,[('valid',1)],(7,9),[Recipe(delete=128),Recipe('down','chain',.1,128),Recipe('joint','chain',.05,128)],verify=True)
    else:lab('reports/fold/fuse-dev135','raw',48,16,[('valid',8)],mask(30),development(),verify=True)
