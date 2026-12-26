"""Ranking protocol for the two MLPs at position zero, zero text, zero labels, no gradients."""
from counter import *
def average_rank(m,x,end=11):
    scores=t.zeros((m.core,m.w['model.layers.layers.0.mlp.down_proj.weight'].shape[1]),device=m.dev,dtype=t.float64)
    h=x
    table=[]
    for step in range(end):
        for j in range(2):
            s,k,v=regions(m,h,j)
            p=v.view(*v.shape[:-1],-1,m.d).repeat_interleave(4,-2).flatten(-2)
            h=h+m.linear(p,s+'self_attn.o_proj').float()
            y=m.norm(h,s+'post_attention_layernorm')
            u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
            A=m.w[s+'mlp.down_proj.weight']
            d=F.linear(u,A);h=h+d
            if step>=3:
                # Take arithmetic mean of fractional squared contributions to each output state.
                energy=A.square().sum(0)*u.square()/h.square().sum(-1,keepdim=True).clamp(min=1e-10)
                scores[j]+=energy.mean(0)
                table.append(energy.mean(0))
    return scores,t.stack(table)
def program(m,h,opts,span=10,start=3):
    allkv=[];traj=[h]
    for s in range(start,span):
        if s==opts['pulse']:h=h*opts['scale']
        for j in (0,1):
            h,r=condition(m,h,j,s,opts)
            allkv.append(r)
        traj.append(h)
    return t.stack(allkv,1),t.stack(traj,1)
def diagnostics(h,x,span=10,start=3):
    ref,msg=x
    clock,signal=h
    assert clock.shape==ref.shape and signal.shape==msg.shape
    d=(clock-ref).norm(dim=-1)/ref.norm(dim=-1).clamp(min=1e-8)
    cos=F.cosine_similarity(clock,ref,-1)
    kv=(signal-msg).norm(dim=-1)/msg.norm(dim=-1).clamp(min=1e-8)
    key=kv[:,:,0];value=kv[:,:,1]
    peak=lambda x:F.cosine_similarity(x[:,1:],x[:,:-1],-1).argmin(1)+start+1
    r=peak(ref);a=peak(clock)
    return dict(correct=float((r==a).float().mean()),mean_error=float((a-r).abs().float().mean()),
                ref=float(r.float().median()),turn=float(a.float().median()),
                key=float(key.mean()),value=float(value.mean()),keymax=float(key.max()),valuemax=float(value.max()),
                **{'err'+str(j+start):float(v) for j,v in enumerate(d.mean(0))},
                **{'cos'+str(j+start):float(v) for j,v in enumerate(cos.mean(0))})
@t.inference_mode()
def pilot_rank(dest='reports/native/rank',n=32,dev='cpu'):
    import json
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m=shrink(model('llama',dev));tic=time.monotonic()
    ids=np.random.default_rng(32858).choice(128000,64,replace=False)
    x=m.E[t.as_tensor(ids,device=m.dev)]
    score,table=average_rank(m,x[:32])
    idx=score.argsort(1,descending=True).cpu().numpy()
    np.savez_compressed(dest/'data.npz',score=score.cpu().numpy(),idx=idx,table=table.cpu().numpy())
    print('top16',idx[:,:16],flush=True)
    _,z=signal(m,x[32:32+n],3)
    start=z[:,-1];base=parse('natural')
    msgs,h=program(m,start,base)
    rows=[]
    for size in [4,8,16,32,64,128,256,512,1024]:
        for attention in [True,False]:
            opts=dict(base,attention=attention,keep=idx[:,:size].tolist())
            a,b=program(m,start,opts)
            row=diagnostics((b,a),(h,msgs))
            rows.append(dict(size=size,attention=attention,**row))
            record(dest,rows)
            print(size,int(attention),*(round(row[k],4) for k in ('correct','mean_error','key','value','cos8','cos9','cos10')),round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':t.set_num_threads(1);pilot_rank()
