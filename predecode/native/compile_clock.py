"""Static rank-one compilation into a tied attention output.
X is traced with the desired intervention already acting on earlier states.
No position or time input is added to the deployed network.
"""
from dose import t,np,F,Path,time,model,att,ids,readout,early,addend,expand,write,sweep
from contextlib import contextmanager
import math,sys,hashlib
stem='model.layers.layers.0.'
OUT=stem+'self_attn.o_proj.weight'
def packet(m,path='reports/native/dose/dose.f32'):
    path=Path(path);raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='a9e34368871879fee13f4e240c64449134d88bb8ace61fce5053329a6f1b9965'
    return expand(m,t.tensor(np.frombuffer(raw,'<f4'),device=m.dev))
def target(h,k=8,scale=3.,start=4,last=6):
    y=h.new_zeros((k,*h.shape[:2]))
    y[start-1:last,:,1:]=scale
    return y
def trace(m,h,k=8,force=None,states=False):
    """Record all inputs to the first block O matrix.  One forward call per time."""
    if force is not None:assert force.shape==(k,*h.shape)
    inputs=[];z=[h]
    for i in range(k):
        y=m.norm(h,stem+'input_layernorm')
        q,b,v=[m.linear(y,stem+'self_attn.'+p+'_proj') for p in 'qkv']
        x=att(q,b,v,m.cs,m.sn,m.d)
        inputs.append(x)
        h=h+m.linear(x,stem+'self_attn.o_proj').float()
        if force is not None:h=h+force[i]
        for j in (1,2,3):h=h+addend(m,h,j)
        if states:z.append(h)
    return t.stack(inputs),t.stack(z) if states else h
@contextmanager
def install(m,upd,rounding=False):
    ref=m.w[OUT]
    assert ref.shape==upd.shape and ref.dtype==t.float32
    W=ref+upd
    if rounding:W=W.bfloat16().float()
    m.w[OUT]=W
    try:yield W-ref
    finally:m.w[OUT]=ref
def solve(X,y,alpha=0.,units=False):
    """X[n,d], y[n] or y[n,r].  alpha uses a dimensionless ridge scale."""
    X=X.double();y=y.double()
    if units:
        w=X.norm(dim=1).clamp(min=1e-14)
        X=X/w[:,None]
        y=y/w.reshape(len(w),*([1]*(y.ndim-1)))
    if alpha==0:
        q=t.linalg.lstsq(X.cpu(),y.cpu(),rcond=1e-12,driver='gelsd')
        return q.solution.to(X.device)
    if len(X)<X.shape[1]:
        G=X@X.T
        G.diagonal().add_(alpha*G.diagonal().mean())
        return X.T@t.linalg.solve(G,y)
    G=X.T@X
    G.diagonal().add_(alpha*G.trace()/len(X))
    return t.linalg.solve(G,X.T@y)
def basis(m,u,d,k=8,scale=3.,start=4,last=6):
    h=m.enter(u)[0]
    goal=target(h,k,scale,start,last)
    X,Y=trace(m,h,k,goal[...,None]*d,True)
    base,z=trace(m,h,k,states=True)
    raw,_=m.trajectory(u,k)
    assert t.equal(z[-1],raw[-1])
    if start==4 and last==6:
        check=next(sweep(m,raw,[('std','standard',scale*d)],[k],cap=len(u)))[-1]
        assert t.equal(Y[-1],check)
    return X,base,goal,Y,z
def fits(X,base,goal,alphas=(0.,1e-6,1.e-4,.01,.1)):
    g=goal.flatten()
    for controlled,signals in [('forced',X),('raw',base)]:
        x=signals.flatten(0,-2)
        for units in (False,True):
            for alpha in alphas:
                v=solve(x,g,alpha,units)
                residual=(x.double()@v-g.double()).norm()/g.double().norm()
                yield f'{controlled}-{int(units)}-{alpha:g}',v.float(),float(residual),controlled,int(units),alpha
def signal(X,goal,d,delta):
    actual=X@delta.T
    z=(actual@d)/d.square().sum()
    ideal=goal[...,None]*d
    diff=actual-ideal
    rest=(actual-z[...,None]*d)
    den=ideal.norm().clamp(min=1e-12)
    return dict(relative=float(diff.norm()/den),offaxis=float(rest.norm()/den),
         rmsgate=float((z-goal).square().mean().sqrt()),
         sender=float(z[:,:,0].square().mean().sqrt()),maxgate=float((z-goal).abs().max())),z
def rel(a,b):
    return float((a-b).double().norm()/b.double().norm())
def inspect(stats):
    a,b,c,d=stats.mean((0,1),dtype='d')
    return dict(agree=100*a,accuracy=100*b,nll=c,kl=d)

@t.inference_mode()
def pilot(dest='reports/native/compile',dev='cpu',quick=False):
    m=model('llama',dev)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    d=packet(m)
    U=t.as_tensor(np.load('reports/native/schedule/8-noise-separate-24.npz')['inputs'],device=dev)
    X,base,Y,H,Z=basis(m,U,d)
    assert X.shape==(8,1,24,1536)
    S=t.linalg.svdvals(X.flatten(0,-2).double())
    print('fit rank',int((S>1.e-8).sum()),'min/max',float(S[-1]),float(S[0]),'norm d',float(d.norm()),flush=True)
    V=ids(m,'validation',1,48,offset=2300)
    x,xb,g,h,z=basis(m,V,d)
    goal=m.exit(m.step(m.step(z[8],None,8),None,9))
    book={};named=[];stat=[];traces=[];paths=[]
    h0=z[0];K=8
    for name,val in [('full',goal),('raw',m.exit(z[8])),('pulse',m.exit(h[8])),('head',m.exit(early(m,h0,8))),
                    ('constant',m.exit(trace(m,h0,8,t.full_like(g,3.)[...,None]*d)[1]))]:
        a=readout(m,goal,V,val[None])[0]
        book[name]=inspect(a)
        stat.append(a);named.append(name)
        print(name,book[name],flush=True)
    grid=(0.,1.e-4) if quick else (0.,1.e-6,1.e-4,.01,.1)
    records=[];vectors=[]
    for label,v,res,scheme,units,mu in fits(X,base,Y,grid):
        vectors.append(v)
        error0=rel(X@v,Y)
        delta=t.outer(d,v)
        for rounding in (0,1):
            name=label+'-'+str(rounding)
            with install(m,delta,rounding) as D:
                if not quick or scheme=='forced' and mu==0.:
                    tc,hc=trace(m,Z[0],8,states=True)
                    diag,_=signal(tc,Y,d,D)
                    err=rel(hc[8],H[8]);worst=max(rel(a,b) for a,b in zip(hc,H))
                else:diag={'relative':float('nan')};err=worst=float('nan')
                q,ht=trace(m,h0,8,states=True)
                probe,f=signal(q,g,d,D)
                item=m.exit(ht[8])
                if mu==0 and scheme=='forced' and not units:
                    check=m.trajectory(V,8)[0][8]
                    assert t.equal(check,ht[8])

            rec=dict(method=name,scheme=scheme,units=units,alpha=mu,rounded=rounding,fit_residual=res,
                forced_gate_open=error0,train_state=err,train_worst=worst,train_output=diag['relative'],
                eval_open=rel(x@v,g),eval_state=rel(ht[8],h[8]),matrix=float(D.norm()/m.w[OUT].norm()),**probe)
            a=readout(m,goal,V,item[None])[0]
            vals=inspect(a)
            rec.update(vals)
            rec['share']=(book['raw']['kl']-vals['kl'])/(book['raw']['kl']-book['pulse']['kl'])
            rec['pass_target']=int(rec['share']>=.8 and rec['nll']<book['raw']['nll'])
            stat.append(a);named.append(name);records.append(rec);traces.append(f.cpu().numpy())
            paths.append([rel(a,b) for a,b in zip(ht,h)])
            print(name,np.round([rec[key] for key in ('fit_residual','train_state','relative','sender','nll','kl','share')],6),round(time.monotonic()-start,1),flush=True)
            write(dest/'scores.csv',records)
            np.savez_compressed(dest/'dev.npz',singular=S.cpu().numpy(),direction=d.cpu().numpy(),vectors=t.stack(vectors).cpu().numpy(),
                stats=np.stack(stat),methods=named,traces=np.stack(traces),state=np.array(paths),cal=U.cpu().numpy(),target=g.cpu().numpy())
    write(dest/'baselines.csv',[dict(method=k,**val) for k,val in book.items()])
    print('selected',min(records,key=lambda r:r['kl']),flush=True)
if __name__=='__main__':t.set_num_threads(1);pilot(quick='quick' in sys.argv)
