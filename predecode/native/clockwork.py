"""Interventions on the implicit step of shared-weight LMs, without labels or gradients."""
from panel import *
def cachepath(tag,key,n,T,K,offset):
    return BASE/f'path-{tag}-{key}-{n}-{T}-{K}-{offset}.npy'
def stash(tag='llama',keys=('train','validation','noise','blank'),n=2,T=128,K=10,offset=0,bs=8):
    if all(cachepath(tag,s,n,T,K,offset).exists() for s in keys):return
    m=model(tag,'cpu')
    # No readout is needed to extract the stream.
    m.head=None
    for name in list(m.w):
        if name in ('lm_head.weight','output.output.weight'):del m.w[name]
    seq=[ids(m,key,n,T,offset=offset) for key in keys]
    start=time.monotonic()
    with t.inference_mode():
        z,p=trace(m,t.cat(seq),bs,K)
        for j,key in enumerate(keys):
            a=t.stack([x[j*n:(j+1)*n] for x in z]+[p[j*n:(j+1)*n]])
            assert t.isfinite(a).all()
            np.save(cachepath(tag,key,n,T,K,offset),a.numpy())
    print('trace elapsed',time.monotonic()-start,flush=True)
def load(tag,key,n,T,K,offset=0):
    a=t.as_tensor(np.load(cachepath(tag,key,n,T,K,offset)))
    assert len(a)==K+2
    return list(a[:-1]),a[-1]
def shift(states,i,j,sel='all'):
    h=states[j]-states[i]
    if sel=='first':return h[0,0]
    elif sel=='last':return h[0,-1]
    elif sel=='second':return h[0,1]
    elif sel=='skip':h=h[:,4:]
    elif sel=='one':h=h[:1]
    elif sel=='half':h=h[:,:h.shape[1]//2]
    elif sel=='median':return h.flatten(0,1).median(0).values
    elif sel!='all':raise KeyError(sel)
    return h.mean((0,1))
def cos(x,y):
    return (x.flatten()@y.flatten()/(x.norm()*y.norm()).clamp(min=1e-12)).item()
def profile(tag='llama',keys=('train','validation','noise','blank'),n=2,T=128,K=10,offset=0):
    samples={k:load(tag,k,n,T,K,offset)[0] for k in keys}
    ref=samples[keys[0]];dest=Path('reports/native/clock-'+tag);dest.mkdir(exist_ok=True,parents=True)
    stats=[]
    for i in range(K):
        for j in sorted({i+1, min(i+K//2,K),K}):
            d=ref[j]-ref[i]
            w=shift(ref,i,j);e=w.square();g=t.argsort(e,descending=True)
            row=dict(model=tag,start=i,end=j,norm=float(w.norm()),left=float(mag(ref[i]).mean()),right=float(mag(ref[j]).mean()),
                explained=float(e.sum()/d.square().sum(-1).mean()),top=int(g[0]))
            for k in [1,2,4,8,16,32,64,128]:row['top'+str(k)]=float(e[g[:k]].sum()/e.sum())
            for key,states in samples.items():
                for sel in ('all','first','skip','last'):
                    c=shift(states,i,j,sel)
                    row[key+'_'+sel]=cos(w,c);row[key+'_'+sel+'_size']=float(c.norm()/w.norm())
            stats.append(row)
            if j-i==1 or j-i==K//2:
                print(i,j,*(round(row[k],4) for k in ['explained','top1','top16','top64','validation_all','noise_all','blank_all','noise_first']),row['top'],flush=True)
    record(dest,stats,'phase')
if __name__=='__main__':
    t.set_num_threads(1);stash();profile()
