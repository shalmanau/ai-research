"""Frozen first-position KV interventions on two collections of non-overlapping documents."""
from common_signal import *
from scheduler_controls import early
import os,json,hashlib
def scale_profile(w,n=128):
    p=w.detach().cpu().double().numpy()
    t0=np.arange(4,24,dtype='d')
    lo=np.zeros_like(p);hi=np.full_like(p,1.e13)
    for _ in range(120):
        mid=(lo+hi)/2
        test=1/(1+mid[...,None]*t0)
        lower=test.mean(-1)>p
        lo=np.where(lower,mid,lo);hi=np.where(lower,hi,mid)
    C=(lo+hi)/2
    table=1/(1+C[...,None]*np.arange(n))
    if n>=24:assert np.max(np.abs(table[...,4:24].mean(-1)-p))<1e-8
    return t.as_tensor(table.swapaxes(-1,-2),dtype=t.float32,device=w.device)
def positional(m,x,V,P):
    assert P.shape[2]==x.shape[1]
    h=x
    for i,op in enumerate(V):
        for j in (0,1):
            delta=condense(op[j][None],P[i,j][None])
            branch=addend(m,h,2*j)
            advance=project(m,delta,j)
            h=h+t.cat([branch[:,:1],branch[:,1:]+advance[:,1:]],1)
            h=h+addend(m,h,2*j+1)
    return h
def specs(m,u,z,msg,noise,weights,light=False):
    yield 'ref','full',z[10]
    yield 'ref','early',z[8]
    yield 'ref','leading',early(m,z[0],8)
    d=t.as_tensor(noise['change'],device=m.dev)
    v=d[:,:,1]
    score=noise['integrated'].sum(-1)
    plain=t.zeros_like(d);plain[:,:,1]=v
    p=render(m,z,msg,t.stack([d,d-plain,plain]),8,3)
    yield 'switch','all',p[0];yield 'switch','k',p[1]
    W=t.as_tensor(weights['weight'],device=m.dev)
    if not t.equal(t.as_tensor(weights['V'],device=m.dev),v):raise ValueError('incompatible profiles')
    actuals=[z for z in controls(v,W,score,fast=light) if z[1] in ('value','early4','inverted4','late','shuffle','reverse','noise','noise4','ones','meanhead','until6','at8','at4') or z[0]=='random4']
    for group,key,value,profile in actuals:
        h=actual(m,z[3],8,3,value[None],profile[None] if profile is not None else None)[0]
        if key=='value':
            assert error(h[:,1:],p[2,:,1:])<.0005
        assert error(h[:,0],z[8][:,0])<.0005
        yield group,key,h
    P=scale_profile(W,u.shape[1])
    W2=P[:,:,4:-1].mean(2)
    for key,array in [('average',W2[:,:,None,:].expand_as(P)),('per-position',P)]:
        yield 'length',key,positional(m,z[3],v,array)
    if light:return
    for group,name,value in baseline_masks(msg):
        h=z[3]
        for j in range(3,8):h=replay(m,h,value,j)
        yield group,name,h
    for label,idx in [('early1',1),('early2',2),('early8',8),('skip4',-4)]:
        r=np.argsort(np.argsort(-score.ravel(),kind='stable')).reshape(score.shape)
        mask=(r<idx) if idx>0 else (r>=-idx)
        change=d*t.as_tensor(mask,device=m.dev)[...,None]
        yield 'switch',label,render(m,z,msg,change[None],8,3)[0]
    for j in [0,1]:
        subset=t.zeros_like(v)
        subset[:,0,1]=v[:,0,1]
        if j:subset[:,1,2]=v[:,1,2]
        yield 'lane',str(j+1),actual(m,z[3],8,3,subset[None])[0]
def write_slice(dst,stats,keys,which):
    arr=np.concatenate(stats,axis=1)
    sums=[]
    for i,((group,name),x) in enumerate(zip(keys,arr)):
        a,b,d,e=x.astype('d').mean((0,1))
        sums.append(dict(split=which,index=i,group=group,method=name,blocks=len(x),positions=x.shape[0]*x.shape[1],
                         agree=100*a,accuracy=100*b,nll=d,kl=e))
    assert np.isfinite(arr).all() and len(set(keys))==len(keys)
    np.savez_compressed(dst/(which+'.npz'),stats=arr,keys=np.array(keys))
    write(dst/(which+'.csv'),sums)
@t.no_grad()
def main(dest,dev='cpu',batch=8,light=False):
    from hstart import sample,digest
    m=model('llama',dev)
    noise=dict(np.load('signals/switch.npz'));weights=dict(np.load('signals/coef.npz'))
    out=Path(dest);out.mkdir(exist_ok=True,parents=True)
    time0=time.monotonic();manifest={}
    for key in ('test','news'):
        src=key+'_extra';seq=sample(m,key)[src]
        base=seq['ids'][:1] if light else seq['ids']
        uses=[set(x.tolist()) for x in seq['clusters']]
        assert all(not(g & other) for i,g in enumerate(uses) for other in uses[i+1:])
        manifest[src]={'ids_sha':digest(base),'rows_sha':digest(seq['rows']),'groups_sha':digest(seq['clusters'])}
        (out/'map.json').write_text(json.dumps(manifest,indent=2))
        u=t.as_tensor(base,device=m.dev)
        stats=[];ids0=None
        for i in range(0,len(u),batch):
            q=u[i:i+batch]
            z,msg=setup(m,q)
            hist=list(specs(m,q,z,msg,noise,weights,light))
            names=[(a,b) for a,b,_ in hist]
            if ids0 is None:ids0=names
            assert ids0==names
            ref=m.exit(z[10]);bank=t.stack([m.exit(h) for _,_,h in hist])
            stats.append(readout(m,ref,q,bank,chunk=128))
            write_slice(out,stats,names,src)
            print(src,i+len(q),len(ids0),round(time.monotonic()-time0,2),flush=True)
