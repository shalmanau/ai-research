"""Intervene on V, on the per-head read weights, or directly on the residual."""
from transmit import *
def controls(V,W,score,fast=False):
    first4=np.argsort(np.argsort(-score.ravel(),kind='stable')).reshape(score.shape)<4
    active=t.tensor(first4[:,:,1],device=V.device,dtype=V.dtype)[...,None]
    assert int(active.sum())==4
    yield 'actual','value',V,None
    yield 'actual','early4',V*active,None
    yield 'actual','inverted4',-V*active,None
    yield 'actual','late',V*t.tensor([0,0,0,1,1],device=V.device)[:,None,None,None],None
    yield 'actual','shuffle',V.roll(1,2),None
    yield 'actual','reverse',V.flip(0),None
    yield 'fixed','noise',V,W
    yield 'fixed','noise4',V*active,W
    yield 'fixed','ones',V,t.ones_like(W)
    if fast:return
    yield 'fixed','average',V,W.mean(0,keepdim=True).expand_as(W)
    yield 'fixed','inverted',-V,W
    yield 'fixed','reverse',V.flip(0),W
    yield 'fixed','shuffle',V.roll(1,2),W
    yield 'fixed','meanhead',V,W.mean(2,keepdim=True).expand_as(W)
    for c in (.25,.5,.75,1.25,1.5,2.):
        yield 'fixed',str(c),V,W*c
        yield 'actual',str(c),V*c,None
    for i in [3,4,5,6,7]:
        wt=t.arange(5,device=V.device)==i-3
        yield 'actual','at'+str(i+1),V*wt[:,None,None,None],None
        yield 'actual','until'+str(i+1),V*wt.flip(0).cumsum(0).flip(0)[:,None,None,None],None
        yield 'fixed','at'+str(i+1),V*wt[:,None,None,None],W
    # Uniformly permute 4 selected vehicles at the same block-times (3 in block 0, 1 in block 1)
    for seed in range(10):
        g=np.random.default_rng(4137+seed)
        sel=t.zeros_like(active)
        for q,b,m in zip(*np.where(first4[:,:,1])):
            new=g.choice(3)
            sel[q,b,new]=1
        yield 'random4',str(seed),V*sel,None
def rollout(m,x,V,W,score,fast,batch=6):
    groups=list(controls(V,W,score,fast))
    for fixed in [False,True]:
        cases=[q for q in groups if (q[-1] is not None)==fixed]
        for j in range(0,len(cases),batch):
            subset=cases[j:j+batch]
            examples=t.stack([c[2] for c in subset])
            weights=t.stack([c[3] for c in subset]) if fixed else None
            out=actual(m,x,8,3,examples,weights)
            for h,(group,key,_,_) in zip(out,subset):yield group,key,h
def baseline_masks(msg,k=8):
    raw=msg[:,:k*2]
    true=raw[:,6:]
    for kind in ['k','v','kv']:
        for style in ['zero','average']:
            choices=t.zeros_like(true)
            if style=='average':
                p=true.reshape(len(msg),-1,2,2,384)
                choices=p.mean(dim=1,keepdim=True).expand_as(p).reshape_as(true)
            dst=t.cat([raw[:,:6],choices],1)
            yield style,kind,blended(raw,dst,kind)
@t.no_grad()
def pilot(m,dest,split='validation',n=1,T=48,fast=True,offset=0):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    root=Path('reports/native')
    data=np.load(root/'transmit'/'noise24.npz')
    V,W=(t.tensor(data[s],device=m.dev) for s in ('V','weight'))
    info=np.load(root/'switch'/'noise-8.npz')
    score=info['integrated'].sum(-1)
    u=ids(m,split,n,T,offset=offset)
    z,msg=setup(m,u);rec=Recorder(m,u,m.exit(z[10]),dest,split,time.monotonic())
    rec.add(z[10],'ref','native',10,-1);rec.add(z[8],'ref','native',8,-1)
    for group,key,h in rollout(m,z[3],V,W,score,fast,batch=max(1,18//n)):
        assert error(h[:,0],z[8][:,0])<.00015
        rec.add(h,group,key,8,3)
    rec.flush()
    if not fast:
        for h,group,key,k in stream(m,z[3],3,list(baseline_masks(msg)),[8],stepbatch=16):
            rec.add(h,group,key,k,3)
        rec.flush()
    for r in rec.rows:print(r['method'],r['treatment'],r['agree'],r['nll'],r['kl'],flush=True)
    return rec.rows
if __name__=='__main__':t.set_num_threads(1);pilot(model('llama','cpu'),'reports/native/common')
