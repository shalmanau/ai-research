"""A single row scaling in a pre-normalized transformer and a direct equivalence check."""
from counter import *
def split_scale(x,ratio,first):
    h=x*ratio;h[:,0]=first*x[:,0]
    return h
def multipliers(x,ratio,first):
    f=t.full((*x.shape[:-1],1),float(ratio),device=x.device)
    f[:,0]=first
    return f
def variable_norm(m,x,prefix,epsilon):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+epsilon)*m.w[prefix+'.weight']
def velocity(m,x,dt,exact=True):
    eps=m.eps*dt.square() if exact else m.eps
    for j in range(2):
        stem=f'model.layers.layers.{j}.'
        y=variable_norm(m,x,stem+'input_layernorm',eps)
        q,k,v=[m.linear(y,stem+'self_attn.'+c+'_proj') for c in 'qkv']
        x=x+dt*m.linear(att(q,k,v,m.cs,m.sn,m.d),stem+'self_attn.o_proj').float()
        y=variable_norm(m,x,stem+'post_attention_layernorm',eps)
        u=F.silu(m.linear(y,stem+'mlp.gate_proj'))*m.linear(y,stem+'mlp.up_proj')
        x=x+dt*m.linear(u,stem+'mlp.down_proj').float()
    return x
def plans(m,k,wide=False):
    for s in range(1 if wide else 2,k):
        a=(k-s)/(m.L-s)
        # Compare matched variable rates and a head start at position zero.
        for delay in ([a,1.,.5,1.3] if wide else [a,1.]):
            yield s,'joint',a,delay
        yield s,'start',a,1.
        if wide:
            for c in [a**.5,a**1.5,a**.75,.9,.8]:
                if abs(a-c)<.00001:continue
                for delay in [c,1.]:
                    yield s,'joint',c,delay
                yield s,'start',c,1.
def sample(m,z,pre,k,wide=False,bs=12):
    plan=list(plans(m,k,wide));n=len(z[0])
    for s in sorted(set(r[0] for r in plan)):
        todo=[r for r in plan if r[0]==s]
        count=max(1,bs//n)
        for j in range(0,len(todo),count):
            batch=todo[j:j+count]
            y=t.cat([split_scale((z if kind=='joint' else pre)[s],ratio,first) for _,kind,ratio,first in batch])
            for i in range(s,k):y=m.step(y,None,i)
            for meta,h in zip(batch,y.split(n)):
                yield h,meta
def earlier(m,z,k):
    d=m.L-k
    h=z[0].clone();h[:,0]=z[d][:,0]
    seq=[h]
    for i in range(k):
        h=m.step(h,None,i);seq.append(h)
    return seq
def compare(m,z,rec,k,wide=False):
    pre=earlier(m,z,k)
    rec.add(z[k],'ref','native',k,-1)
    rec.add(pre[k],'leading','only',k,0)
    for h,(s,kind,ratio,first) in sample(m,z,pre,k,wide):
        rec.add(h,kind,f'{ratio:.7f}-{first:.7f}',k,s)
    rec.flush()
@t.inference_mode()
def dev_dilate(dest,m=None,dev='cpu',light=False,wide=False):
    if 'cuda' in dev:t.cuda.set_device(dev)
    m=m or model('llama',dev)
    n,T=(1,48) if light else (6,128)
    u=ids(m,'validation',n,T)
    z,p=m.trajectory(u);truth=m.exit(z[-1])
    rec=Recorder(m,u,truth,dest,'validation',time.monotonic())
    rec.add(z[-1],'ref','native',m.L,-1)
    for k in ([8] if light else [5,6,7,8,9]):
        compare(m,z,rec,k,wide=wide)
    return rec.rows
@t.inference_mode()
def verify(m,dest,dev='cpu'):
    rows=[]
    u=ids(m,'validation',2,27)
    z,_=m.trajectory(u)
    g=t.Generator(device=m.dev);g.manual_seed(1293)
    for s in [0,2,5]:
        f=(.45+1.25*t.rand((*u.shape,1),device=m.dev,generator=g))
        h=z[s]*f;x=z[s];v=z[s]
        for j in range(s,min(m.L,s+5)):
            h=m.step(h,None,j)
            x=velocity(m,x,1./f)
            v=velocity(m,v,1./f,False)
            y=m.exit(h)
            w=variable_norm(m,x,'model.norm',m.eps/f.square())
            err=lambda a,b:float((a-b).norm()/b.norm())
            rows.append(dict(start=s,step=j+1,relative=err(x*f,h),relative_normalized=err(w,y),unchanged_epsilon=err(m.exit(v),y)))
    record(dest,rows,'verify')
    assert max(r['relative_normalized'] for r in rows)<.0005
    print('max errors',*(max(r[k] for r in rows) for k in ('relative','relative_normalized','unchanged_epsilon')),flush=True)
if __name__=='__main__':
    t.set_num_threads(1);m=model('llama','cpu')
    q=Path('reports/native/abcpu');q.mkdir(exist_ok=True,parents=True)
    dev_dilate(q,m,light=True);verify(m,q)
