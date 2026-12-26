"""Finite alphabets, exact marginalisation over hidden paths and causality checks."""
from segment_model import *
from itertools import product

def exhaustive():
    n=6
    m=3
    rng=np.random.default_rng(51537)
    outcomes=np.array(list(product(range(m),repeat=n)),int)
    width=np.zeros((len(outcomes),n,n),np.int64)
    same=np.zeros_like(width)
    p=np.zeros((len(outcomes),n))
    bg=np.zeros_like(p)
    g=np.zeros_like(p)
    f=np.zeros_like(width,dtype=float)
    q=np.zeros_like(f)
    # Every policy depends on the known prefix only. The random distributions vary across prefixes.
    for i in range(n):
        for pref in product(range(m),repeat=i):
            ix=np.flatnonzero((outcomes[:,:i]==pref).all(-1))
            p[ix,i]=rng.dirichlet(np.ones(m))[outcomes[ix,i]]
            bg[ix,i]=rng.dirichlet(np.ones(m))[outcomes[ix,i]]
            if i:
                g[ix,i]=rng.uniform(.2,.8)
                q[ix,i,:i]=rng.dirichlet(np.ones(i))
                f[ix,i,:i]=rng.random(i)
                for s in range(i):
                    width[ix,i,s]=rng.integers(1,min(L,i-s)+1)
                    same[ix,i,s]=np.cumprod(outcomes[ix,i:]==outcomes[ix,s:s+n-i],axis=-1).sum(-1)
            else:q[ix,i,:]=1./n
    data=dict(width=t.tensor(width),lcp=t.tensor(same))
    for mode in ('token','span','hybrid'):
        ff={'token':np.zeros_like(f),'span':np.ones_like(f),'hybrid':f}[mode]
        policy=tuple(t.from_numpy(v) for v in (q,g,ff))
        j,h=jumps(data,policy,t.tensor(bg))
        base=t.tensor(p)
        for delta in (None,DELTA):
            full=forward_paths(base,j,h,delta)
            if mode=='token':
                closed=one_token_paths(base,policy[0],policy[1],data['lcp'],t.tensor(bg))
                t.testing.assert_close(closed[int(delta is not None)],full,rtol=0.,atol=2.e-12)
            terminal=full[:,-1].exp().numpy()
            np.testing.assert_allclose(terminal.sum(),1.,atol=2.e-13,rtol=0.)
            if delta is None:
                ll=train_nll(data,policy,t.tensor(bg))
                t.testing.assert_close(-ll*n,full[:,-1],atol=1.e-12,rtol=0.)
            # Independently enumerate the next segment decision and continue from its endpoint.
            for row,tokens in enumerate(outcomes):
                mass=np.zeros(n+1);mass[-1]=1.
                inactive=np.zeros(n+1);inactive[-1]=1.
                hazard=0. if delta is None else -math.expm1(-delta)
                for i in range(n-1,-1,-1):
                    next_mass=(1-g[row,i])*bg[row,i]*mass[i+1]
                    for s in range(i):
                        fraction=q[row,i,s]*g[row,i]
                        if tokens[s]==tokens[i]:
                            next_mass+=fraction*(1-ff[row,i,s])*mass[i+1]
                        length=min(width[row,i,s],n-i)
                        if (tokens[s:s+length]==tokens[i:i+length]).all():
                            next_mass+=fraction*ff[row,i,s]*mass[i+length]
                    mass[i]=next_mass
                    inactive[i]=hazard*mass[i]+(1-hazard)*p[row,i]*inactive[i+1]
                target=mass[0] if delta is None else inactive[0]
                assert abs(math.log(target)-full[row,-1].item())<2.e-12
            for i in range(n+1):
                prefixes=terminal.reshape(m**i,-1).sum(-1)
                np.testing.assert_allclose(full[:,i].exp().numpy(),np.repeat(prefixes,m**(n-i)),atol=2.e-13,rtol=0.)
            if delta is not None:
                excess=(F.pad(base.log().cumsum(-1),(1,0))-full)[:,1:]/t.arange(1,n+1)
                assert excess.max().item()<=delta+1.e-12
            print('exhaustive',mode,delta,len(terminal),'sum',float(terminal.sum()),flush=True)
    return 6*len(outcomes)

def causal():
    c=Core(21713)
    x=t.from_numpy(load('segment-train',6)['tokens']).long()
    b=features(c,x)
    from posterior_update import derivative_check
    derivative_check(b)
    model=CacheMixture('hybrid').eval()
    model.gate.data.uniform_(-.6,.6)
    model.choice.data.uniform_(-.6,.6)
    model.score.data.uniform_(-.6,.6)
    scores=model(**visible_only(b))
    for cut in (1,9,38,64,92,96):
        change=x.clone()
        change[:,cut:]=x.flip(0)[:,cut:]
        after=features(c,change)
        for key in ('src','query','width'):
            t.testing.assert_close(after[key][:,:cut],b[key][:,:cut],rtol=0.,atol=1.e-6)
        for old,new in zip(scores,model(**visible_only(after))):
            t.testing.assert_close(old[:,:cut],new[:,:cut],rtol=0.,atol=1.e-6)
        short=features(c,x[:,:cut+1])
        for key in ('src','width'):
            t.testing.assert_close(short[key],b[key][:,:cut,:cut],rtol=0.,atol=.002)
        t.testing.assert_close(short['query'],b['query'][:,:cut],rtol=0.,atol=.00002)
    # Independent symbol-level construction for every valid source slot.
    for row,tokens in enumerate(x.tolist()):
        for i in range(T):
            for s in range(i):
                w=1
                while w<L and s+w<i and LEX[tokens[s+1]] and PART[tokens[s+w+1]]:w+=1
                assert w==int(b['width'][row,i,s])
                same=0
                while same<L and i+same<T and tokens[s+same+1]==tokens[i+same+1]:same+=1
                assert same==int(b['lcp'][row,i,s])
    policy=double_policy(scores)
    bg=b['temp'][:,:,2]
    base=b['temp'][:,:,0]
    j,h=jumps(b,policy,bg)
    unprotected=forward_paths(base,j,h)
    terminal=train_nll(b,policy,bg)
    t.testing.assert_close(-terminal*T,unprotected[:,-1],rtol=0.,atol=1.e-10)
    terminal.mean().backward()
    assert all(t.isfinite(par.grad).all() for par in model.parameters())
    print('causality, visible lengths, gradients and independent endpoint calculation passed')
    return len(x)*T*(T-1)//2

if __name__=='__main__':
    count=exhaustive()
    slots=causal()
    write_json(SEG/'checked.json',dict(exhaustive_paths=count,checked_slots=slots,peak_mib=peak()))
