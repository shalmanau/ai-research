"""Two independent summary producers and a decoder for a disordered block interface."""
from propagate import *
import adapter as ad
PREP=('raw','diff','block','rms','diff-rms')
def summarize(arr,d=4):
    covs=[]
    for name in PREP:
        K,mu,_,_=moments(process(arr,name),d)
        if name=='raw':avg=mu
        covs.append(K)
    return covs,avg
def hidden_transform(y,p,q):
    return change_basis(y.reshape(-1,y.shape[-1]),p,q).reshape(y.shape)
def blind(A,B,d=4,trace=None):
    """No examples, labels, activations, unblinding maps or random keys available."""
    a,u=A;b,v=B
    pairs=[(transform(x,d),transform(y,d)) for x,y in zip(a,b)]
    pi,conf,_=propose(pairs)
    X,Y=map(list,zip(*[(s[-1],t[-1]) for s,t in pairs[:2]]))
    p,R=expand(X,Y,pi,conf,32,observer=trace)
    # Choose the sign of the recovered frame field using the mean vectors.
    return p,project(R,(None,u),(None,v[p]))
def fit(tag,k,lang,size,d=4,seed=713424,dest='reports/links',save=True,teacher=None):
    path=Path(dest);path.mkdir(exist_ok=True,parents=True)
    tagcode=f'{tag}-cascade-{lang}-{size}-{k}-{d}-{seed}'
    rng=np.random.default_rng(seed)
    x=get(teacher or tag,'wiki',k,size);y=get(tag,lang,k,size)
    if teacher:tagcode+='-via-'+teacher
    assert len(x)==len(y)==size
    n=x.shape[-1]//d;perm=rng.permutation(n);q=rot(n,d,rng)
    y=hidden_transform(y,perm,q)
    a=summarize(x,d);b=summarize(y,d)
    del x,y
    steps=[]
    def record(*args):steps.append([np.copy(k) for k in args[:4]])
    start=time.monotonic()
    p,R=blind(a,b,d,record)
    out=dict(tag=tag,source=teacher or tag,k=k,lang=lang,blocks=size,d=d,seed=seed,**metrics(p,R,perm,q))
    for j,I,z,u in steps:
        out['selected'+str(j)]=len(I)
        out['ok'+str(j)]=int((perm[z[I]]==I).sum())
        out['before'+str(j)]=int((perm[z]==np.arange(n)).sum())
        out['after'+str(j)]=int((perm[u]==np.arange(n)).sum())
    print(tagcode,out,round(time.monotonic()-start,1),flush=True)
    label=str(path/tagcode)
    if save:ad.save(perm,q,{'cascade':(p,R)},label)
    return label,out
def write(rows,dest):
    with open(dest,'w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def sweep():
    rows=[]
    for k in (12,4,20):
        for size in (48,24,12):
            for lang in ('sber','news'):
                _,r=fit('q05',k,lang,size);rows.append(r)
                write(rows,'results/cascade-transfer.csv')
def runoutput():
    import performance as pf
    pf.reader.dtype=pf.t.float32;pf.t.set_num_threads(1)
    label,r=fit('sm',16,'sber',48)
    write([r],'results/cascade-sm.csv')
    model=pf.reader.Decoder('sm','cpu')
    for test in ('x-ru','test'):
        pf.evaluate(model,16,label,test,48,['cascade'],'results/native-ae-sm-'+test,bs=6,chunk=128)
if __name__=='__main__':
    if sys.argv[1]=='transfer':sweep()
    elif sys.argv[1]=='eval':runoutput()
