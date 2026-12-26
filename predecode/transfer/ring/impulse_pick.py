"""Compute a shortlist without gradients. Fit one BF16 constant by time-integrated value matching."""
from impulse_model import *
SEEDS=(711043,711044,711045)
def rms(x,dim=None):return x.square().mean(dim=dim).sqrt()

def addresses(m,states,tape):
    interval=slice(m.a,m.k)
    speed=float(rms((states[:,m.a+1:m.k+1]-states[:,m.a:m.k]).norm(dim=-1)))
    rows=[]
    for j,b in enumerate(m.blocks):
        h=tape['h'][:,j];x=tape['x'][:,j];g=tape['gate'][:,j];u=tape['up'][:,j]
        align=F.linear(F.normalize(h[interval],dim=-1),b['down'].T)
        radial=(g[interval]*u[interval]*align).mean(1).abs().mean(0)
        leading=radial.topk(4).indices.tolist()
        share=float(radial[leading].sum()/radial.sum())
        cap=256*float(b['up'].abs().max())
        for rank,r in enumerate(leading):
            signal=g[:,:,r,None]*x
            q=rms(signal[interval].mean(1),0)
            q0=rms(signal[0],0)
            sel=q/(q0.square()+.01*q0.square().mean()).sqrt().clamp_min(1.e-20)
            c1=int(q.argmax());c2=int(sel.argmax())
            dnorm=float(b['down'][:,r].norm())
            for c,method in dict([(c2,'specific'),(c1,'both' if c1==c2 else 'magnitude')]).items():
                gain=float(rms(signal[interval,:,c]))*dnorm
                scale=m.r/(m.k-m.a)*speed/max(gain,1.e-20)
                rows.append(dict(j=j,row=r,col=c,method=method,radial=float(radial[r]),rank=rank+1,
                                 radial_share=float(radial[r]/radial.sum()),four_share=share,
                                 magnitude=float(q[c]),specific=float(sel[c]),initial_rms=float(q0[c]),
                                 speed=speed,gain=gain,scale=scale,cap=cap,before=float(b['up'][r,c])))
    return rows

def candidates(rows):
    seen=set()
    for pos,a in enumerate(rows):
        for power in range(-3,4):
            for sign in (-1,1):
                e=Edit(a['j'],a['row'],a['col'],a['before'],
                       bf(a['before']+sign*min(a['cap'],2.**power*a['scale'])))
                if not e.delta or e in seen:continue
                seen.add(e)
                yield pos,power,sign,e

def score(m,y,v):
    # y[edit,ID,clock,value], v[ID,clock,value]
    k,a,r=m.k,m.a,m.r
    power=lambda x:x.square().sum((-1,-2))
    integral=lambda x:power(x.cumsum(-2))
    target=v[:,a+r:k+r]
    nom=integral(y[...,a:k,:]-target)
    den=integral(v[:,a:k]-target).clamp_min(1.e-20)
    early=power(y[...,:a,:]-v[:,:a])/power(v[:,:a]).clamp_min(1.e-20)
    return nom/den,early

@t.inference_mode()
def run(m,seed):
    tic=time.perf_counter();dest=OUT/m.tag/str(seed);dest.mkdir(exist_ok=True,parents=True)
    ids=np.random.default_rng(seed).choice(m.vmax,6,replace=False)
    h=m.enter(ids)
    s,v,tape=m.single(h,m.L,trace=True)
    rows=addresses(m,s,tape)
    write(rows,dest/'addresses.csv')
    print(m.tag,seed,'IDs',ids,'addresses',[(a['j'],a['row'],a['col'],a['method']) for a in rows],flush=True)
    options=list(candidates(rows))
    table=[]
    for start in range(0,len(options),32):
        group=options[start:start+32]
        z,y,_=m.single(h,m.k,edits=[p[-1] for p in group])
        dist,penalty=score(m,y,v)
        for i,(p,power,sign,e) in enumerate(group):
            err=dist[i]+penalty[i]
            if not t.isfinite(err).all():raise ValueError((e,err))
            table.append(dict(**asdict(e),score=float(err.mean()),std=float(err.std(unbiased=False)),
                              signal=float(dist[i].mean()),early=float(penalty[i].mean()),
                              address=p,method=rows[p]['method'],power=power,sign=sign,
                              **{f'id{j}':float(x) for j,x in enumerate(err)}))
    table.sort(key=lambda d:d['score'])
    write(table,dest/'scores.csv')
    a=table[0];edit=Edit(**{k:a[k] for k in ('j','row','col','before','after')}) if a['score']<1 else None
    # Recompute the selected score via direct replacement and test exact rollback.
    if edit:
        m.apply(edit)
        w,y,_=m.single(h,m.k);nom,pen=score(m,y[None],v)
        direct=float((nom+pen).mean())
        m.apply(edit,undo=True)
        s2,v2,_=m.single(h,m.L)
        assert t.equal(s2,s) and t.equal(v2,v)
        assert abs(direct-a['score'])<.01
    else:direct=1.
    info=dict(model=m.tag,pin=m.pin,L=m.L,k=m.k,J=m.J,seed=seed,ids=ids.tolist(),addresses=len(rows),probes=len(table),
              selected=asdict(edit) if edit else None,score=min(1.,a['score']),direct=direct,elapsed=time.perf_counter()-tic,
              checked_undo=bool(edit),raw={f:sha(dest/f) for f in ('scores.csv','addresses.csv')})
    dump(info,dest/'choice.json')
    print('selected',info,flush=True)
    return info
if __name__=='__main__':
    tags=sys.argv[1:] or list(MODELS)
    for tag in tags:
        net=Core(tag)
        for seed in SEEDS:run(net,seed)
        del net
