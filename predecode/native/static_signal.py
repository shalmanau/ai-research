"""Fit a clock to grouped-query head differences. BB, no per-step input at test time."""
from compile_clock import *
from dataclasses import dataclass
import json
def center(x,heads=4,d=128):
    # Input features are grouped in KV-major, then query-head-major order.
    y=x.reshape(*x.shape[:-1],-1,heads,d)
    return (y-y.mean(-2,keepdim=True)).reshape_as(x)
def nulltest():
    t.manual_seed(493)
    for H,D,G in [(4,128,3),(3,7,8),(2,6,1),(8,12,5)]:
        v=t.randn((6,H*G*D),dtype=t.float64)
        w=center(v,H,D)
        q=t.randn((18,G,D),dtype=t.float64).repeat_interleave(H,-2).flatten(-2)
        assert float((w@q.T).abs().max())<1.e-10
        assert t.allclose(center(w,H,D),w)
        assert t.allclose((w*(v-w)).sum(1),t.zeros(6,dtype=v.dtype),atol=1.e-10)
    print('GQA first-position nullspace and orthogonal projection tests OK',flush=True)
@dataclass
class Source:
    x:t.Tensor
    h:t.Tensor
    g:t.Tensor
    states:t.Tensor
    ids:t.Tensor
def source(m,U,d):
    h=m.enter(U)[0]
    goal=target(h,8)
    X,Y=trace(m,h,8,goal[...,None]*d,True)
    H=Y[:-1]+m.linear(X,stem+'self_attn.o_proj')
    assert H.shape==X.shape
    # FP32 accumulation introduces small residuals. Identical heads imply X P = 0.
    assert float(center(X[:,:,0]).norm())<1e-4
    return Source(X,H,goal,Y,U)
def summarize(s):
    out=[]
    for i in range(len(s.x)):
        x=s.x[i,:,1:]
        n=s.h[i,:,1:].norm(dim=-1)
        out.append(dict(step=i+1,size=len(n.flatten()),r10=float(n.quantile(.1)),r50=float(n.median()),r90=float(n.quantile(.9)),
                normx=float(x.norm(dim=-1).median()),contrast=float(center(x).norm(dim=-1).median()),target=float(s.g[i,:,1:].mean())))
    return out
def metric(s,p):
    # p=1 is squared relative reconstruction error in residual-stream units.
    r=s.h.norm(dim=-1).double()
    return (r.median()/r.clamp(min=1e-7)).pow(p)
def scan(m,train,hold,d,name,dest):
    """One spectral factorization per weighting. Compare with/without projection at equal ridge."""
    alphas=[1.e-10,1.e-8,1.e-6,1.e-4,.001,.01,.1,1.,10.]
    candidates=[];rows=[]
    for protect in (True,False):
        X=train.x.reshape(-1,m.D).double()
        g=train.g.flatten().double()
        if protect:X=center(X)
        for p in (0.,.5,1.):
            a=metric(train,p).flatten()
            u=X*a[:,None];y=g*a
            # Work in the smaller space. SVD of u is unnecessary.
            dual=len(u)<m.D
            gram=u@u.T if dual else u.T@u
            L=t.linalg.eigh(gram)
            lam=gram.trace()/len(u)
            target=L.eigenvectors.T@(y if dual else u.T@y)
            levels=t.tensor(alphas,dtype=t.float64,device=m.dev)
            den=L.eigenvalues[:,None].clamp(min=0)+levels[None]*lam
            opt=L.eigenvectors@(target[:,None]/den)
            v=(u.T@opt if dual else opt).T
            if protect:v=center(v)
            v=v.float()
            pred=hold.x@v.T
            w=metric(hold,1.).float()
            g0=hold.g
            rel=((pred-g0[...,None])*w[...,None]).flatten(0,-2).norm(dim=0)/(w*g0).norm()
            plain=(pred-g0[...,None]).flatten(0,-2).norm(dim=0)/g0.norm()
            # Do not let near-zero early steps drown out the whole late signal.
            cost=t.log1p(rel)+t.log1p(plain)
            for i,mu in enumerate(alphas):
                r=pred[:,:,0,i]
                score=float(cost[i])
                rows.append(dict(data=name,protect=int(protect),power=p,alpha=mu,training=float((train.x@v[i]-train.g).norm()/train.g.norm()),
                   eval_relative=float(rel[i]),eval_uniform=float(plain[i]),eval_first=float(r.square().mean().sqrt()),
                   rel_layer=float(d.norm()*v[i].norm()/m.w[OUT].norm()),cost=score))
                candidates.append(v[i])
            print('fit',name,int(protect),p,round(float(cost.min()),5),end=' ',flush=True)
            print('at',alphas[int(cost.argmin())],flush=True)
            write(dest/(name+'-ridge.csv'),rows)
    V=t.stack(candidates)
    np.savez_compressed(dest/(name+'-bank.npz'),v=V.cpu().numpy(),tokens=train.ids.cpu().numpy(),validation=hold.ids.cpu().numpy())
    return rows,V

def choices(rows,V):
    # The protected search also evaluates the unconstrained winner's exact hyperparameters.
    pair=lambda r:(r['power'],r['alpha'])
    combos=set()
    for protect in (1,0):
        pool=[(q,i) for i,q in enumerate(rows) if q['protect']==protect]
        keys=sorted(pool,key=lambda z:z[0]['cost'])
        combos.add(pair(keys[0][0]))
        if protect:combos.add(pair(min(pool,key=lambda z:z[0]['eval_uniform'])[0]))
    for i,r in enumerate(rows):
        if pair(r) in combos:yield i,r,V[i]
def evaluate(m,d,v,hold,goal,rounding=False):
    with install(m,t.outer(d,v),rounding=rounding) as D:
        post,y=trace(m,hold.states[0],8,states=True)
        probes,act=signal(post,hold.g,d,D)
        a=readout(m,goal,hold.ids,m.exit(y[8])[None])[0]
        rs=float((y[8,:,0]-hold.states[8,:,0]).norm()/hold.states[8,:,0].norm())
        ph=rel(y[8],hold.states[8])
    return dict(**inspect(a),**probes,sender_state=rs,final=ph),a,act
def target10(m,z):
    return m.exit(m.trajectory(z.ids,10)[0][-1])
def rng(m,n,T,seed):
    return t.as_tensor(np.random.default_rng(seed).integers(0,128000,(n,T),dtype='int64'),device=m.dev)
@t.inference_mode()
def fit(dest='reports/native/contrast',dev='cpu',quick=False,skip=False):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic();m=model('llama',dev)
    d=packet(m)
    U=t.as_tensor(np.load('reports/native/schedule/8-noise-separate-24.npz')['inputs'],device=dev)
    proxy=source(m,rng(m,4 if not quick else 1,48 if not quick else 20,734287),d)
    challenge=source(m,rng(m,1,32,279313),d)
    goal=target10(m,challenge)
    choices_all=[];allval=[]
    for name,B in [('one',U),('many',rng(m,16 if not quick else 2,32,488449))]:
        if skip:
            import csv
            rows=[{k:float(v) if k!='data' else v for k,v in r.items()} for r in csv.DictReader(open(dest/(name+'-ridge.csv')))]
            bank=t.as_tensor(np.load(dest/(name+'-bank.npz'))['v'],device=dev)
        else:
            src=source(m,B,d)
            profile=summarize(src)
            write(dest/(name+'-norms.csv'),profile)
            print('source',name,'elapsed',round(time.monotonic()-t0,1),flush=True)
            rows,bank=scan(m,src,proxy,d,name,dest)
        for i,r,v in choices(rows,bank):
            vals,a,act=evaluate(m,d,v,challenge,goal)
            choices_all.append(dict(index=i,**r,**vals))
            allval.append(v)
            write(dest/'challenge.csv',choices_all)
            print('calib',name,i,'KL',round(vals['kl'],4),'gate',round(vals['relative'],4),'sender',vals['sender_state'],flush=True)
    # Select once by diagnostics, before loading the evaluation language.
    selections=[]
    for group in ('one','many'):
        for protect in (1,0):
            pool=[i for i,r in enumerate(choices_all) if r['data']==group and r['protect']==protect]
            top=min(pool,key=lambda i:choices_all[i]['kl'])
            selections.append(top)
    wh=[i for i in selections if choices_all[i]['protect']]
    winner=min(wh,key=lambda i:choices_all[i]['kl'])
    v=allval[winner]
    modelstate=[choices_all[i] for i in selections]
    (dest/'choice.json').write_text(json.dumps(dict(preferred=choices_all[winner],by_scope=modelstate),indent=2))
    np.savez_compressed(dest/'solution.npz',right=v.cpu().numpy(),left=d.cpu().numpy(),pool=t.stack([allval[i] for i in selections]).cpu().numpy())
    print('preferred',choices_all[winner],flush=True)
    text(m,d,dest,[(r['data']+'-'+str(int(r['protect'])),allval[i]) for r,i in zip(modelstate,selections)],v)

def text(m,d,dest,bank,v):
    U=ids(m,'validation',1,48,offset=2300)
    validation=source(m,U,d)
    goal=target10(m,validation)
    z,_=m.trajectory(U,8)
    base={'raw':z[8],'pulse':validation.states[8],'constant':trace(m,z[0],8,t.full_like(validation.g,3.)[...,None]*d)[1]}
    refs={k:inspect(readout(m,goal,U,m.exit(h)[None])[0]) for k,h in base.items()}
    (dest/'reference.json').write_text(json.dumps(refs,indent=2))
    records=[];stat=[];traces=[]
    shuffle=v.reshape(3,4,128).roll(1,dims=1).flatten()
    R=np.random.default_rng(288272).standard_normal(len(v))
    random=center(t.tensor(R,dtype=t.float32,device=m.dev))
    bank+=[('shuffle',shuffle),('random',random*v.norm()/random.norm())]
    for name,val in bank:
        for rounded in (0,1):
            values,a,act=evaluate(m,d,val,validation,goal,bool(rounded))
            share=(refs['raw']['kl']-values['kl'])/(refs['raw']['kl']-refs['pulse']['kl'])
            rec=dict(mode=name,rounded=rounded,preferred=int(t.equal(v,val)),**values,share=share,pass_target=int(share>=.8 and refs['raw']['nll']>values['nll']))
            records.append(rec);stat.append(a);traces.append(act.cpu().numpy())
            print(name,rounded,np.round([rec[k] for k in ('sender_state','final','relative','kl','nll','share')],7),flush=True)
            write(dest/'scores.csv',records)
            np.savez_compressed(dest/'dev.npz',stats=np.stack(stat),output=np.stack(traces))
if __name__=='__main__':
    t.set_num_threads(1);nulltest()
    if 'tests' not in sys.argv:fit(quick='quick' in sys.argv,skip='reuse' in sys.argv)
