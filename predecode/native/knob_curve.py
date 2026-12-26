"""A single recurrent BF16 coefficient, observed on out-of-sample vocabulary IDs."""
from knob import *
import json
ORIGINAL=.49609375
LEVELS=(-64.,-56.,-48.,-40.,-36.,-32.,-28.,-24.,-20.,-16.,-12.,-10.,-8.,-6.,-4.,-2.,0.,ORIGINAL,2.,4.,6.,8.,10.,12.,16.,20.,24.,28.,32.,40.,48.,56.,64.)
STEPS=tuple(range(6,15))
def dial(a):
    assert bf(a)==a
    return Edit('0.mlp.up_proj',3051,762,ORIGINAL,float(a))
def simulate(m,x,weight,H=18,mode='write'):
    """Whole autonomous recurrent map, no K or Q can influence a unique admissible source."""
    h=x;Z=[h];gates=[];shapes=[]
    op=dial(weight)
    if mode=='write':set_value(m,op)
    try:
        for i in range(H):
            for j in ('0.','1.'):
                def w(key):return m.w[j+key]
                def norm(h,key):return F.rms_norm(h,(1536,),w(key),1.e-5)
                v=F.linear(norm(h,'input_layernorm'),w('self_attn.v_proj'))
                p=v.view(*v.shape[:-1],3,128).repeat_interleave(4,-2).flatten(-2)
                h=h+F.linear(p,w('self_attn.o_proj'))
                y=norm(h,'post_attention_layernorm')
                g=F.linear(y,w('mlp.gate_proj'))
                up=F.linear(y,w('mlp.up_proj'))
                hid=F.silu(g)*up
                h=h+F.linear(hid,w('mlp.down_proj'))
                if j=='0.':
                    gates.append(g[:,3051])
                    if mode!='write':
                        effect=(op.delta*y[:,op.col]*F.silu(g[:,op.row]))[:,None]*w('mlp.down_proj')[:,op.row]
                        parallel=((effect*h).sum(-1,keepdim=True)/h.square().sum(-1,keepdim=True))*h
                        orth=effect-parallel
                        if mode=='sum':h=h+effect
                        elif mode=='radial':h=h+parallel
                        elif mode=='orth':h=h+orth
                        elif mode=='angle':h=(h+effect)*(h.norm(dim=-1,keepdim=True)/(h+effect).norm(dim=-1,keepdim=True))
                        elif mode=='length':h=h*((h+effect).norm(dim=-1,keepdim=True)/h.norm(dim=-1,keepdim=True))
                        else:raise KeyError(mode)
            Z.append(h)
    finally:
        if mode=='write':set_value(m,op,True)
    states=t.stack(Z)
    assert t.isfinite(states).all()
    return states,t.stack(gates)
def events(z,g):
    # Entry 0 of the comparisons below is the update from completed step 3 to step 4.
    rad=z.norm(dim=-1)
    c=F.cosine_similarity(z[3:-1],z[4:],-1).clamp(min=-1,max=1)
    def first(flag):
        at=flag.to(t.int8).argmax(0)+4
        return t.where(flag.any(0),at,-1)
    closed=first(g[3:]<=0)
    active=(g[2]>0)
    closed=t.where(active,closed,t.full_like(closed,-2))
    return dict(angle45=first(c<=math.sqrt(.5)),peak=c.argmin(0)+4,quarter=first(rad[4:]<=rad[3]*.25),
                gate=closed),dict(norm=rad,cos=c,g=g)
def stats(record,after,method,H=18):
    out=[]
    for key,v in record.items():
        a=v.cpu().numpy()
        b=np.where(a<0,H+1,a)
        # Exclude left-censored gate events. Right-censored observations remain in the denominator.
        b=b[a!=-2];mean=np.mean(b) if len(b) else float('nan')
        def quant(level):
            if not len(b):return ''
            u=float(np.quantile(b,level,method='inverted_cdf'))
            return int(u) if u<=H else ''
        out.append(dict(weight=after,method=method,event=key,n=len(a),observed=int((a>=0).sum()),
            excluded=int((a==-2).sum()),right=int((a==-1).sum()),median=quant(.5),q10=quant(.1),q90=quant(.9)))
    return out

def arrays(data):return {k:t.stack([r[k] for r in data]).cpu().numpy() for k in data[0]}
@t.inference_mode()
def run(dest='reports/native/knob-depth',quick=False):
    m=First();out=Path(dest);out.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    rng=np.random.default_rng(108614)
    codes=rng.choice(np.setdiff1d(np.arange(128000),source_ids(4)),272,replace=False)
    x=m.enter(codes[:8 if quick else 256])
    vals=(ORIGINAL,-24.,16.) if quick else LEVELS
    hist=[];measure=[]
    assert len(LEVELS)==33
    for v in vals:
        z,g=simulate(m,x,v)
        obs,traces=events(z,g)
        hist.append({**obs,**traces})
        lines=stats(obs,v,'write');measure+=lines
        print(v,[r['median'] for r in lines],[r['right'] for r in lines],round(time.monotonic()-t0,2),flush=True)
        save_csv(out/'turns.csv',measure)
    np.savez_compressed(out/'turns.npz',**arrays(hist),source=codes[:len(x)],levels=vals)
    xs=m.enter(codes[-16:])
    history=[];audit=[];summary=[]
    for v in ((-24.,) if quick else (-24.,-19.375,ORIGINAL,6.4375,16.,24.)):
        ref,_=simulate(m,xs,v)
        for mode in ('write','sum','radial','orth','length','angle'):
            a,g=simulate(m,xs,v,mode=mode)
            obs,traces=events(a,g)
            rr=(a-ref).norm(dim=-1)/ref.norm(dim=-1)
            history.append({**obs,**traces,'rel':rr})
            summary+=stats(obs,v,mode)
            audit.append(dict(weight=v,mode=mode,relmean=float(rr.mean()),relmax=float(rr.max()),
                          rel8=float(rr[8].mean()),rel12=float(rr[12].mean())))
            print('split',v,mode,float(rr.mean()),[r['median'] for r in summary[-4:]],flush=True)
    np.savez_compressed(out/'splits.npz',**arrays(history),source=codes[-16:])
    save_csv(out/'split-report.csv',audit);save_csv(out/'split-events.csv',summary)
if __name__=='__main__':
    t.set_num_threads(1);run()
