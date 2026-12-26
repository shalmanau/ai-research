"""One-token dynamics of the tied Llama network. Paths never read any later positions."""
from clockwork import *
from llama import Llama
class First:
    def __init__(self,dev='cpu',tag='llama'):
        from safetensors import safe_open
        assert tag=='llama'
        self.dev=dev;self.tag=tag;self.w={};self.q=4;self.d=128
        with safe_open(get(tag,'model.safetensors'),framework='pt',device='cpu') as f:
            for k in f.keys():
                if k=='model.embed_tokens.weight':self.E=f.get_tensor(k)
                elif 'layers.layers' in k and 'q_proj' not in k and 'k_proj' not in k:
                    self.w[k.removeprefix('model.layers.layers.').removesuffix('.weight')]=f.get_tensor(k).to(device=dev,dtype=t.float32)
    def enter(self,inputs):
        return self.E[t.as_tensor(inputs,dtype=t.long,device='cpu')].to(self.dev,t.float32)
    def advance(self,h,parts=False):
        h0=h;data=[]
        for i in ['0.','1.']:
            W=lambda k:self.w[i+k]
            y=F.rms_norm(h,(1536,),W('input_layernorm'),1e-5)
            v=F.linear(y,W('self_attn.v_proj'))
            v=v.view(*v.shape[:-1],-1,self.d).repeat_interleave(self.q,-2).flatten(-2)
            v=F.linear(v,W('self_attn.o_proj'))
            h=h+v
            y=F.rms_norm(h,(1536,),W('post_attention_layernorm'),1e-5)
            x=F.silu(F.linear(y,W('mlp.gate_proj')))*F.linear(y,W('mlp.up_proj'))
            u=F.linear(x,W('mlp.down_proj'))
            h=h+u
            if parts:data.extend((v,u))
        if parts:return h,t.stack(data)
        return h
def scale_values():
    return [0.1,.2,.3,.4,.5,.6,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.]
def response(m,indices,scales,start=5,end=16):
    x=m.enter(indices);g=[x]
    for i in range(start):g.append(m.advance(g[-1]))
    v=t.as_tensor(scales,device=m.dev,dtype=t.float32)
    h=g[-1][None]*v[:,None,None]
    lengths=[mag(h)];radial=[];angle=[];charges=[]
    for i in range(start,end):
        nxt,parts=m.advance(h,True)
        d=mag(h);e=mag(nxt)
        ri=dot(parts,h[None])/d[None].clamp(min=1e-8)
        charges.append(ri)
        radial.append(dot(nxt-h,h)/d.clamp(min=1e-8))
        angle.append(dot(nxt,h)/(e*d).clamp(min=1e-8))
        lengths.append(e)
        h=nxt
    return dict(pre=t.stack([mag(q) for q in g]),length=t.stack(lengths),radius=t.stack(radial),
                cos=t.stack(angle),branches=t.stack(charges))
@t.inference_mode()
def run(dest='reports/native/timer',n=64,start=5,end=16,seed=32858,dev='cpu'):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic();m=First(dev)
    ids=np.random.default_rng(seed).choice(128000,n,replace=False)
    scales=scale_values()
    # Position zero is independent of every downstream token. Verify against complete paths.
    tok=Tokenizer.from_file(str(get('llama','tokenizer.json')))
    m.tok=tok
    check=load('llama','validation',2,128,10)[0]
    test=tokens(m,'validation',2,128)
    x=m.enter(test[:,0])
    for i,h in enumerate(check):
        err=float((x-h[:,0]).norm()/h[:,0].norm())
        print('comparison',i,err,flush=True)
        assert err<.0005
        if i+1<len(check):x=m.advance(x)
    print('start',n,round(time.monotonic()-t0,1),flush=True)
    out=response(m,ids,scales,start,end)
    dataset={k:v.cpu().numpy() for k,v in out.items()}
    np.savez_compressed(dest/'scales.npz',**dataset,scale=scales,token=ids)
    table=[]
    for j,factor in enumerate(scales):
        length=dataset['length'][:,j]
        delta=dataset['cos'][:,j]
        time0=length.argmin(0)+start
        event=np.where(length<2e4,np.arange(start,end+1)[:,None],end+1).min(0)
        bend=delta.argmin(0)+start+1
        counts=lambda v:','.join(f'{u}:{(v==u).sum()}' for u in np.unique(v))
        table.append(dict(scale=factor,start=start,n=n,median_min=np.median(time0),median_bend=np.median(bend),median_first=np.median(event),
                           min_distribution=counts(time0),bend_distribution=counts(bend),first_distribution=counts(event)))
        print('pulse',factor,counts(time0),counts(bend),counts(event),flush=True)
    record(dest,table)
    print('elapsed',time.monotonic()-t0,flush=True)
if __name__=='__main__':t.set_num_threads(1);run()
