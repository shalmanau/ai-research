"""Mechanisms internal to the first token of Mihara Llama2x10. 
Log the largest signed radial MLP contributions and the heads exposed to context.
"""
from single import *
def signed_top(q,r,weights,names):
    V=F.linear(r,weights.T)
    contrib=(V*q).mean(0)
    top=contrib.abs().argsort(descending=True)
    total=contrib.sum()
    row=dict(total=float(total),absolute=float(contrib.abs().sum()))
    for depth in [1,2,4,8,16,32,64,128,256,512,1024]:
        topk=top[:depth]
        row['frac'+str(depth)]=float(contrib[topk].sum()/total)
        row['power'+str(depth)]=float(contrib[topk].abs().sum()/contrib.abs().sum())
    for i in range(10):
        row['key'+str(i)]=str(names[int(top[i])])
        row['value'+str(i)]=float(contrib[top[i]])
    return row
def dist(v):
    x=v.mean(0)
    p=x.abs().argsort(descending=True)
    return dict(norm=float(mag(v).mean()),cv=float(mag(v).std()/(mag(v).mean()+1e-14)),
                common=float(x.square().sum()/v.square().sum(1).mean()),
                coordinate=int(p[0]),mass=float(x[p[0]].square()/x.square().sum()))
def circuit(m,ids,end=14,modify=None):
    h=m.enter(ids);D=h.shape[1];r0=F.normalize(h,dim=1,eps=1e-12)
    z=[h];project=[];decompose=[];deltas=[];V=[]
    for step in range(1,end+1):
        for j in range(2):
            prefix=str(j)+'.'
            W=lambda name:m.w[prefix+name]
            pos=dict(step=step,layer=j)
            pre=h
            r=F.normalize(h,dim=1)
            y=F.rms_norm(h,(1536,),W('input_layernorm'),1e-5)
            v=F.linear(y,W('self_attn.v_proj'))
            v=v.view(*v.shape[:-1],-1,m.d).repeat_interleave(m.q,-2).flatten(-2)
            v=F.linear(v,W('self_attn.o_proj'))
            h=h+v
            y=F.rms_norm(h,(1536,),W('post_attention_layernorm'),1e-5)
            q=F.silu(F.linear(y,W('mlp.gate_proj')))*F.linear(y,W('mlp.up_proj'))
            w=W('mlp.down_proj')
            delta=F.linear(q,w);old=h
            if modify is not None:
                delta=modify(pos,delta,q,w)
            h=h+delta
            decompose.append(dict(**pos,**signed_top(q,r,w,range(q.shape[-1]))))
            for op,x in zip(['in','attn','mlp','out'],[pre,v,delta,h]):
                project.append(dict(**pos,op=op,radial=float(dot(x,r).mean()),cos=float(F.cosine_similarity(x,r).mean()),**dist(x)))
            deltas.append(delta.mean(0));V.append(v.mean(0))
        z.append(h)
    return project,decompose,t.stack(z),t.stack(deltas),t.stack(V)
@t.inference_mode()
def run(dest='reports/native/wiring',seed=32858,n=64,dev='cpu'):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    ids=np.random.default_rng(seed).choice(128000,n,replace=False)
    m=First(dev)
    rows,dec,z,d,v=circuit(m,ids)
    for r in dec[:22]:
        print(r['step'],r['layer'],*(round(r[k],3) for k in ['total','frac1','frac4','frac32','power4']),r['key0'],r['key1'],r['key2'],r['key3'],flush=True)
    record(dest,rows,'summary');record(dest,dec,'sources')
    mean=z.mean(1)
    np.savez_compressed(dest/'decomp.npz',mean=mean.cpu().numpy(),updates=d.cpu().numpy(),attention=v.cpu().numpy())
if __name__=='__main__':t.set_num_threads(1);run()
