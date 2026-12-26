"""Frozen conventional LMs. Does restoring a single row of a pruned block repair the rest?"""
from export import *
import csv,sys,gc
def normx(x):return x.norm(dim=-1,keepdim=True).clamp(min=1e-10)
def angle(a,b):return (1-F.cosine_similarity(a,b,dim=-1)).mean()
def score(m,inp):
    h=m.E[inp].float()
    table=[]
    for i in range(m.L):
        x=block(m,h,i)
        table.append(t.stack([angle(h,x),angle(h[:,:1],x[:,:1])]))
        h=x
    return t.stack(table).cpu().numpy()
def sequences(m):
    real=encoded(m,'wiki',1,T=128)
    high={'raw':49152,'q05':151643,'sm':49152,'sm17':49152,'q15':151643,'qbase':151643}.get(m.tag,len(m.E))
    u=np.random.default_rng(216141).choice(min(high,len(m.E)),128,replace=False)
    return real,t.tensor(u,device=m.dev).long()[None]
def first_profile(m):
    r,y=sequences(m)
    text=score(m,r);noise=score(m,y);single=score(m,y.T)
    return dict(bi=text[:,0],firstword=text[:,1],noise=noise[:,0],single=single[:,0])
def drops(m,S,q=None):
    L=m.L;q=q or L//6
    inner=np.arange(1,L-1)
    for k in ('bi','noise','single','firstword'):
        yield k,tuple(sorted(int(i) for i in inner[np.argsort(S[k][inner],kind='stable')[:q]]))
    yield 'spaced',tuple((L-2*q)//2+2*i for i in range(q))
    yield 'gap',tuple(range((L-q)//2,(L-q)//2+q))
def donor(m,idx=17):
    y=m.E[t.tensor([[idx]],device=m.dev)].float()
    d=[]
    for i in range(m.L):
        h=block(m,y,i)
        d.append(h-y)
        y=h
    return d
def repair(m,h,i,kind,d):
    if kind=='skip':return h
    if kind=='second':
        z=block(m,h[:,:2],i)
        return t.cat([h[:,:1],z[:,1:],h[:,2:]],1)
    x=h[:,:1]
    if kind=='foreign':a=x+d[i]
    else:
        y=block(m,x,i)
        if kind=='first':a=y
        elif kind=='turn':a=y*(normx(x)/normx(y))
        elif kind=='size':a=x*(normx(y)/normx(x))
        elif kind=='two':return t.cat([block(m,h[:,:2],i),h[:,2:]],1)
        elif kind=='first4':return t.cat([block(m,h[:,:4],i),h[:,4:]],1)
        else:raise KeyError(kind)
    return t.cat([a,h[:,1:]],1)
def evaluate(m,ids,cases,d,chunk=8):
    H=m.E[ids].float()
    gold=advance(m,H);inp=ids[:,5:]
    def logp(x):
        y=m.norm(x[:,4:-1],'norm').to(m.E.dtype)
        return F.linear(y,m.head).float().log_softmax(-1)
    ref=logp(gold);dist=ref.exp();best=ref.argmax(-1)
    table={}
    for o in range(0,len(cases),chunk):
        group=cases[o:o+chunk]
        v=[H for _ in group]
        for j in range(m.L):
            work=[];pos=[]
            for l,(name,skip,kind) in enumerate(group):
                if j in skip:v[l]=repair(m,v[l],j,kind,d)
                else:work.append(v[l]);pos.append(l)
            if pos:
                z=block(m,t.cat(work),j)
                for k,sub in zip(pos,z.split(len(ids))):v[k]=sub
        for (name,skip,kind),h in zip(group,v):
            if kind=='first':
                err=(h[:,0]-gold[:,0]).norm()/gold[:,0].norm()
                assert err<.0005,(name,kind,err.item())
            q=logp(h);top=q.argmax(-1)
            z=t.stack([top==best,top==inp,-q.gather(-1,inp[...,None]).squeeze(-1),(dist*(ref-q)).sum(-1)],-1)
            assert t.isfinite(z).all()
            table[name,kind]=z.cpu().numpy()
    return table
def write_csv(p,rows):
    with open(p,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
@t.inference_mode()
def pilot(tag,dev='cpu',dest='reports/first-skip',light=False):
    reader.dtype=t.float32
    m=reader.Decoder(tag,dev)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    s=first_profile(m)
    write_csv(dest/(tag+'-scores.csv'),[dict(layer=i,**{k:float(v[i]) for k,v in s.items()}) for i in range(m.L)])
    print('profiles',tag,{k:np.round(v,3).tolist() for k,v in s.items()},flush=True)
    variants=dict(drops(m,s))
    cases=[('native',(), 'full')]
    for name,layers in variants.items():
        choices=['skip','first']
        if name in ('bi','spaced','gap') and not light:choices+=['second','turn','size','foreign','first4']
        for kind in choices:cases.append((name,layers,kind))
    base=encoded(m,'valid',1,T=64); start=time.monotonic()
    obs=evaluate(m,base,cases,donor(m))
    rows=[]
    for name,layers,kind in cases:
        a,b,c,d=obs[name,kind].mean((0,1),dtype='d')
        drop=1-d/obs[name,'skip'][:,:,3].mean(dtype='d') if layers else 0
        row=dict(model=tag,rule=name,skips='-'.join(map(str,layers)),modification=kind,agree=100*a,accuracy=100*b,nll=c,kl=d,F=drop)
        rows.append(row)
        print(tag,name,kind,row['skips'],np.round([a,b,c,d,drop],5).tolist(),flush=True)
    write_csv(dest/(tag+'-pilot.csv'),rows)
    np.savez_compressed(dest/(tag+'-pilot.npz'),**{'_'.join(k):v for k,v in obs.items()})
    print('completed',tag,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    for name in sys.argv[1:] or ['raw','q05']:
        pilot(name);gc.collect()
