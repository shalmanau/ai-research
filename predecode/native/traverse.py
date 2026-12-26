"""Variable rate execution of tied residual branches, with causal delayed correction."""
from panel import *
def branch(m,h,b):
    # The return value is the residual only and is stored separately from the input.
    layer=b//2
    if m.tag=='stories':
        s=f'core.{layer}.'
        if b%2==0:
            y=m.norm(h,s+'norm1')
            q,k,v=m.linear(y,s+'attn.qkv').chunk(3,-1)
            return m.linear(att(q,k,v,m.cs,m.sn,m.d),s+'attn.proj').float()
        y=m.norm(h,s+'norm2')
        u=F.silu(m.linear(y,s+'mlp.gate'))*m.linear(y,s+'mlp.up')
        return m.linear(u,s+'mlp.down').float()
    if m.tag=='llama':
        s=f'model.layers.layers.{layer}.'
        if b%2==0:
            y=m.norm(h,s+'input_layernorm')
            q,k,v=[m.linear(y,s+'self_attn.'+c+'_proj') for c in 'qkv']
            return m.linear(att(q,k,v,m.cs,m.sn,m.d),s+'self_attn.o_proj').float()
        y=m.norm(h,s+'post_attention_layernorm')
        u=F.silu(m.linear(y,s+'mlp.gate_proj'))*m.linear(y,s+'mlp.up_proj')
        return m.linear(u,s+'mlp.down_proj').float()
    if m.tag.startswith('ifm'):return m.branch(h,layer+1,b%2)
    raise ValueError(m.tag)
def pre(m,x,a,i):
    if m.tag=='stories':return x+m.hint[i]
    if m.tag=='llama':return x
    if m.tag.startswith('ifm'):return x*m.eta+a
    raise ValueError(m.tag)
def post(m,x,a,i):
    return x+a if m.tag=='stories' else x
def spread(n,k,style='equal'):
    assert 1<k<=n
    if style=='equal':q=np.round(np.linspace(0,n-1,k)).astype('i')
    elif style=='front':q=np.floor(np.arange(k)*n/k).astype('i')
    elif style=='dense':
        u=np.arange(k)
        q=u+np.round((n-k)*(u/(k-1))**2).astype('i')
    elif style=='tail':q=n-1-np.array(spread(n,k,'dense'))[::-1]
    elif style=='last':q=np.arange(k);q[-1]=n-1
    elif style=='early':q=np.arange(k)
    elif style=='late':q=np.r_[0,np.arange(n-k+1,n)]
    elif style=='dense2':
        u=np.arange(k)
        q=u+np.floor((n-k)*(u/(k-1))**1.5).astype('i')
    else:raise KeyError(style)
    assert q[0]==0 and max(q)<n and np.all(q[:-1]<q[1:])
    return tuple(map(int,q))
def schedule(m,k,style='equal'):
    if isinstance(style,str):styles=(style,)*4
    else:styles=tuple(style);assert len(styles)==4
    return tuple(spread(m.L,k,s) if isinstance(s,str) else tuple(s) for s in styles)
def planstr(s):return '.'.join(map(str,s))
def decode(s):return tuple(map(int,s.split('.')))
def advance(m,x,a,sched,correction=0.,mode='hold',resolution='branch',capture=False):
    """Update using past values alone. No full cache across core iterations.

    With mode=hold and correction=1 each missing update is integrated by
    linear interpolation once its next observed endpoint becomes available.
    """
    assert resolution in ('loop','branch') and mode in ('hold','linear','ab','drop','boost')
    L=m.L;count=4 if resolution=='branch' else 1
    if count==1:assert all(s==sched[0] for s in sched)
    assert len(sched)==4 and all(s[0]==0 and max(s)<L and sorted(set(s))==list(s) for s in sched)
    mem=[None]*count;actual=[0]*count;series=[]
    for i in range(L):
        if count>1:x=pre(m,x,a,i)
        vals=[]
        for j in range(count):
            times=sched[j];candidate=mem[j]
            if i in times:
                update=branch(m,x,j) if count>1 else m.step(x,a,i)-x
                actual[j]+=1
                add=update
                slope=0.
                if i:
                    t0,u,prev=candidate;gap=i-t0
                    slope=(update-u)/gap
                    if correction and gap>1:
                        # Under linear prediction subtract the extrapolation already paid.
                        h=(update-u)-(gap*prev if mode=='linear' else 0.)
                        add=add+(.5*correction*(gap-1))*h
                    if mode=='ab':
                        nxt=next((v for v in times if v>i),L)
                        add=update*(nxt-i)+slope*((nxt-i)*(nxt-i-1)/2)
                if mode=='boost' or (mode=='ab' and i==0):
                    nxt=next((v for v in times if v>i),L)
                    add=update*(nxt-i)
                mem[j]=(i,update,slope)
            else:
                t0,u,prev=candidate
                if mode in ('drop','boost','ab'):add=None
                elif mode=='hold':add=u
                elif mode=='linear':add=u+(i-t0)*prev
            if capture:vals.append(add)
            if add is not None:x=x+add
        if count>1:x=post(m,x,a,i)
        if capture:series.append((x,vals))
    assert tuple(actual)==tuple(map(len,sched[:count]))
    return (x,series) if capture else x
def cases():
    for style in ('dense','equal','front','tail'):
        for c in (0.,1.):
            yield style,c,'hold','branch'
    for mode,c in [('linear',0.),('linear',1.),('boost',0.),('drop',0.),('ab',0.)]:
        yield 'dense',c,mode,'branch'
    for c in (0.,1.):yield 'dense',c,'hold','loop'
    for style in [('dense','equal')*2,('equal','dense')*2]:
        yield style,1.,'hold','branch'
@t.inference_mode()
def trial(tag='stories',split='storydev',k=4,n=4,T=128,dev='cpu',dest='reports/native/udev'):
    tic=time.monotonic();m=model(tag,dev);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    u=ids(m,split,n,T);z,a=m.trajectory(u);x=z[0];goal=z[-1];gold=m.exit(goal)
    regular=advance(m,x,a,schedule(m,m.L),1.)
    assert t.allclose(regular,goal,rtol=0.,atol=1.e-6)
    stats=[]
    def measure(name,h):
        R=evaluate(m,m.exit(h),u,gold)
        a,b,c,d=R.astype('d').mean((0,1))
        rel=float((h-goal).norm()/(z[k]-goal).norm())
        stats.append(dict(model=tag,test=split,n=n,T=T,k=k,key=name,agree=a*100,accuracy=b*100,nll=c,kl=d,ppl=np.exp(c),rel=rel))
        record(dest,stats)
        np.savez_compressed(dest/(name+'.npz'),values=R)
        print(name,'acc,nll,kl,err',np.round([100*b,c,d,rel],5).tolist(),round(time.monotonic()-tic,1),flush=True)
    measure('native',goal);measure('raw',z[k])
    measure('extrapolate',z[k]+(m.L-k)*(z[k]-z[k-1]))
    for style,c,mode,res in cases():
        sched=schedule(m,k,style)
        name='-'.join([res,style if isinstance(style,str) else '_'.join(style),mode,str(c)])
        h=advance(m,x,a,sched,c,mode,res)
        measure(name,h)
if __name__=='__main__':
    t.set_num_threads(1);trial()
