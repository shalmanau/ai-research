"""Local amplitude of the shared MLP scalar with all incoming states held fixed."""
from clockwork import t,np,cachepath,stash,load,Path,F
from llama import Llama
from stories import att,phases
from source import get,json
from safetensors import safe_open
from knob import save_csv
import hashlib,sys
prefix='model.layers.layers.0.'
r=3051;c=762;before=.49609375;after=-24.;delta=after-before
def partial():
    m=Llama.__new__(Llama);m.dev='cpu';m.dtype=t.float32
    cfg=json.loads(get('llama','config.json').read_text())
    m.cs,m.sn=phases(m.d,cfg['rope_theta'],2048,m.dev,cfg['rope_scaling'])
    with safe_open(get('llama','model.safetensors'),framework='pt',device=m.dev) as p:
        m.w={k:p.get_tensor(k).float() for k in p.keys() if k.startswith(prefix)}
    return m
def profile(m,h,j=0):
    s=f'model.layers.layers.{j}.'
    y=m.norm(h,s+'input_layernorm')
    a=att(*(m.linear(y,s+'self_attn.'+q+'_proj') for q in 'qkv'),m.cs,m.sn,m.d)
    h=h+m.linear(a,s+'self_attn.o_proj')
    x=m.norm(h,s+'post_attention_layernorm')
    gate=m.linear(x,s+'mlp.gate_proj')
    up=m.linear(x,s+'mlp.up_proj')
    down=m.w[s+'mlp.down_proj.weight'][:,r]
    val=F.silu(gate)
    y=h+m.linear(val*up,s+'mlp.down_proj')
    coeff=delta*val[...,r]*x[...,c]
    # Compare against a literal replacement in that row in FP32.
    w=m.w[s+'mlp.up_proj.weight'][r].clone();assert float(w[c])==before
    w[c]=after
    actual=val[...,r]*(x@w-up[...,r])
    err=((actual-coeff).abs()/(coeff.abs()+1.e-3))
    gap=(actual-coeff).abs()*down.norm()/y.norm(dim=-1).clamp(min=1e-8)
    dnorm=coeff.abs()*down.norm()
    size=y.norm(dim=-1).clamp(min=1.e-10)
    norm=dnorm/size
    signed=coeff*(y@down)/size.square()
    orth=(norm.square()-signed.square()).clamp(min=0).sqrt()
    return dict(gate=gate[...,r],open=val[...,r],channel=x[...,c],up=up[...,r],weight=coeff,
       size=size,absolute=dnorm,relative=norm,parallel=signed,orthogonal=orth,check=gap,relative_coef=err),y
def summarize(raw,step,cond,method,stage):
    a={k:u.detach().cpu().double().numpy() for k,u in raw.items()}
    for label,q in [('first',slice(1)),('second',slice(1,2)),('other',slice(1,None)),('body',slice(4,None))]:
        vals={k:x[:,q].reshape(-1) for k,x in a.items()}
        A=vals['gate'];r=vals['relative']
        row=dict(data=cond,step=step,position=label,method=method,stage=stage,n=len(A),
                zeros=int((vals['open']==0).sum()),closed=int((A<=-20.).sum()),positive=int((A>0).sum()),
                above_1e_4=int((r>=1.e-4).sum()),above_1e_2=int((r>=1.e-2).sum()))
        for key,x in vals.items():
            row.update({key+'_'+k:v for k,v in zip(('min','p50','mean','p99','max'),[x.min(),np.median(x),x.mean(),np.quantile(x,.99),x.max()])})
        yield row
@t.inference_mode()
def run():
    t.set_num_threads(1)
    stash('llama')
    m=partial()
    root=Path('reports/native/marker');root.mkdir(exist_ok=True,parents=True)
    records=[];stat=[]
    W=m.w[prefix+'mlp.up_proj.weight']
    print('edit matrix',W.shape,float(W.abs().max()),float(W.norm()),flush=True)
    json.dump(dict(relative_norm=abs(delta)/float(W.norm()),max_weight=float(W.abs().max()),
        before=before,after=after,after_to_max=abs(after)/float(W.abs().max()),
        before_to_std=abs(before)/float(W.std()),after_to_std=abs(after)/float(W.std())),open(root/'weight.json','w'),indent=2)
    for cond in ('validation','train','noise','blank'):
        z,_=load('llama',cond,2,128,10)
        keep={}
        for i in range(0,10,5):
            H=t.cat(z[i:i+5])
            q,_=profile(m,H)
            for name,v in q.items():keep.setdefault(name,[]).append(v.view(5,2,128).cpu().numpy())
            for k in range(5):
                vals={name:v[k*2:k*2+2] for name,v in q.items()}
                out=list(summarize(vals,k+i+1,cond,'natural','direct'))
                records+=out
                u,v=out[0],out[2]
                print(cond,k+i+1,'first / other',*[round(float(w),6) for w in (u['relative_mean'],v['relative_mean'],v['relative_max'],u['gate_mean'],v['gate_mean'])],
                      'zeros',v['zeros'],flush=True)
        np.savez_compressed(root/(cond+'.npz'),**{k:np.concatenate(v) for k,v in keep.items()})
        save_csv(root/'signals.csv',records)
    assert max(r['check_max'] for r in records)<.001
if __name__=='__main__':run()
