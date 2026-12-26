"""BR. Layer-by-layer reconstruction in an autonomous initial position."""
from axis_prefix import t,np,F,Path,time,sys,gc,core,Single,bf,emit
from axis_pilot import candidates,DIR
from axis_bench import SPEC
import math,collections
def states(single):
    tag=single.tag
    presets,key,best=candidates(tag)
    candidates0={k:q for k,q in presets.items() if k not in ('axis1024','axis256')}
    v=presets['round'];j=int(v.abs().argmax())
    rng=np.random.default_rng(83273)
    with np.load(DIR/(tag+'-candidate.npz')) as x:fp=t.as_tensor(x['q'])
    q=presets['round']-presets['one']
    base=t.zeros_like(q)
    def change(vec):return vec.bfloat16().float()
    candidates0=dict(round=v,exact=fp,minus=q,one=presets['one'],nearest=best,
         minus_norm=change(q*v.norm()/q.norm()),minus_flip=-q,minus_rand=q[rng.permutation(len(q))],
         **{k:a for k,a in candidates0.items() if k not in ('round','one')})
    b,c,old,y=SPEC[tag]
    bos=single.E[b].float()
    edited=bos.clone();edited[c]=y
    candidates0.update(bos=bos,patch=edited)
    # Direction-preserving controls with different amplitudes for the main and complementary signals.
    for scale in [-1.,.125,.25,.5,.75,1.25,1.5,2.,4.]:
        candidates0['main'+str(scale)]=change(q+scale*presets['one'])
        candidates0['rest'+str(scale)]=change(presets['one']+scale*q)
    # Native first hidden state after the first or the second recurrence.
    candidates0['recurrent1']=single.step(bos[None])[0]
    candidates0['recurrent2']=single.step(candidates0['recurrent1'][None])[0]
    spans={}
    d=len(single.layers)
    for k in ['round','minus','one','bos','patch','nearest']:
        for duration in sorted({max(1,d//3),d,single.short*d}):
            label=k+f'-reset{duration}'
            candidates0[label]=candidates0[k].clone()
            spans[label]=duration
    # Clamp main at every layer input in the reset variants.
    labels=list(candidates0);span=t.tensor([spans.get(k,0) for k in labels])
    return labels,t.stack(list(candidates0.values())),span,j

def relative(v):
    ref=v[:1]
    return (v-ref).norm(dim=-1)/ref.norm(dim=-1).clamp(min=1.e-9)
def metrics(x,channel):
    norm=x.norm(dim=-1)
    dot=F.cosine_similarity(x.double(),x[:1].double(),dim=-1)
    angle=t.rad2deg(t.acos(dot.clamp(-1.,1.)))
    ref=x[:1,channel]
    j=(x[:,channel]-ref).abs()/ref.abs().clamp(min=1.e-8)
    return dict(norm=norm,component=x[:,channel],angle=angle,J=j,full_rel=relative(x))
@t.inference_mode()
def run(tag,root):
    tic=time.monotonic()
    single=Single(tag)
    labels,h,spans,c=states(single)
    print(tag,c,len(labels),'rows with',len(single.layers),'physical layers',flush=True)
    total=single.short
    def top_proj(component,weights,x):
        # z @ fc2^T on the requested residual channel. Each row is a decomposition in FFN units.
        projected=x*weights[component]
        idx=projected.abs().argmax(1)
        value=projected.gather(1,idx[:,None])[:,0]
        return dict(total_abs=projected.abs().sum(-1),topunit=idx,topvalue=value)
    input_state=h.clone()
    allstates=[h.clone()];records=[];messages=[];tape=[]
    size=single.G*single.d;d=len(single.layers)
    for l in range(total*d):
        layer=l%d
        nw,w,wo,fw,fc13,fc2=single.layers[layer]
        # Clamps are applied before reading the current layer. All other coordinates pass unchanged.
        h=h.clone();h[spans>l,c]=0.
        y=core.rms(h,nw,single.eps)
        k,v=F.linear(y,w[-2*size:]).chunk(2,-1)
        values=v.reshape(len(h),single.G,single.d).repeat_interleave(single.copies,dim=1).flatten(1)
        attention=F.linear(values,wo);u=h+attention
        y2=core.rms(u,fw,single.eps)
        gate,up=F.linear(y2,fc13).chunk(2,-1)
        act=F.silu(gate)*up
        ffn=F.linear(act,fc2)
        out=u+ffn
        x=top_proj(c,fc2,act)
        before={'input_'+n:q for n,q in metrics(h,c).items()}
        g=x['topunit'][:,None]
        obs=dict(**before,**metrics(out,c),**x,delta_att=attention[:,c],delta_ff=ffn[:,c],
                 att_norm=attention.norm(dim=1),ffn_norm=ffn.norm(dim=1),key_rel=relative(k),
                 value_rel=relative(v),topgate=gate.gather(1,g)[:,0],topup=up.gather(1,g)[:,0])
        assert t.isfinite(out).all()
        basis=t.stack([z.double() for z in obs.values()]).T.cpu().numpy()
        for i,label in enumerate(labels):
            records.append(dict(model=tag,key=label,offset=l,cycle=l//d,layer=layer,channel=c,
                reset=int(spans[i]>l),**dict(zip(obs,basis[i]))))
        allstates.append(out);h=out
        messages.append(t.stack([k,v],dim=1))
        if layer==d-1:
            diag={name:np.round([records[-len(labels)+labels.index(name)][a] for a in ('component','J','angle','key_rel','value_rel')],4).tolist()
                  for name in ['round','one','minus','patch']}
            print(tag,l//d+1,round(time.monotonic()-tic,2),diag,flush=True)
    emit(root/(tag+'-rebuild.csv'),records)
    m=t.stack(messages,1);y=t.stack(allstates,1)
    # Raw trajectories saved locally for path interventions. Publish metrics and a few representative paths.
    sub=[j for j,k in enumerate(labels) if not k.startswith(('rest','main'))]
    for lo in range(0,len(sub),12):
        ids=sub[lo:lo+12]
        np.savez_compressed(root/(tag+f'-rebuild-{lo:02d}.npz'),labels=np.asarray(labels)[ids],
           states=y[ids].numpy(),kv=m[ids].numpy(),span=spans[ids].numpy(),channel=int(c))
    for k in ['minus','one','round','nearest','patch']:
        r=[v for v in records if v['key']==k]
        events=[q['offset'] for q in r if q['J']<.1 and q['angle']<10]
        print(k,'first close',events[0] if events else '-', 'close',len(events),'/',len(r),'last',events[-1] if events else '-')
    check=single.step(input_state[:5])
    err=float((check-y[:5,d]).norm()/check.norm())
    assert err<.0005
    print(tag,'reference one cycle',err,flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    root=Path('reports/native/axis-return');root.mkdir(exist_ok=True,parents=True)
    for tag in sys.argv[1:] or ['muon','ouro']:
        run(tag,root);gc.collect()
