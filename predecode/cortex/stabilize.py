"""Estimate a covariance graph after orthogonally equivariant preprocessing of whole states."""
from invariants import *
def process(x,kind):
    x=x[:,4:].copy()
    for part in kind.split('-'):
        if part=='smooth':x=(x[:,1:]+x[:,:-1])*.5
        elif part=='diff':x=x[:,1:]-x[:,:-1]
        elif part=='double':x=x[:,2:]-x[:,:-2]
        elif part=='block':x-=x.mean(1,keepdims=True)
        elif part=='center':x-=x.mean((0,1),keepdims=True)
        elif part=='rms':x/=np.sqrt((x*x).mean(-1,keepdims=True)).clip(min=1e-10)
        elif part=='clip':
            norm=np.linalg.norm(x,axis=2,keepdims=True);cap=np.median(norm)
            x*=np.minimum(1,cap/norm.clip(min=1e-8))
        elif part=='position':x-=x.mean(0,keepdims=True)
        elif part=='raw':pass
        else:raise KeyError(part)
    return x.reshape(-1,x.shape[-1])
def quick(X,Y,steps=20):
    names=['f0','f1','f2']
    a=[standardize(z) for z in X];b=[standardize(z) for z in Y]
    pri=seeds(X,Y);prior=unit(sum(pri))
    for method in ('fine','mid','raw','coarse','both','joint'):
        f={'fine':2,'mid':1,'raw':0}.get(method)
        r=prior if f is None else pri[f]
        P=sink(r)
        for it in range(steps):
            if f is not None:sc=[f]
            elif method=='coarse':sc=[0 if it<4 else 1 if it<10 else 2]
            elif method=='both':sc=[0,1] if it<6 else [1,2]
            else:sc=[0,1,2]
            sim=sum(normscore(a[i]@P@b[i].T) for i in sc)/len(sc)
            P=sink((sim+.42*r)*min(4,2+it*.5))
        p=mapping(P)
        vals=[float(np.mean((u*v[np.ix_(p,p)]).sum(1))) for u,v in zip(a,b)]
        yield method,p,vals
def go(tag='sm',lang='sber',layer=16,n=48,d=4,seed=713424):
    t0=time.monotonic();x=get(tag,'wiki',layer,n);y=get(tag,lang,layer,n)
    rows=[];pi={}
    for prep in ['raw','rms','diff','diff-rms','rms-diff','block','block-rms','center-rms','smooth','position','clip','center-clip','rms-block','rms-diff-rms','diff-clip']:
        X,Y=process(x,prep),process(y,prep)
        A,B,source,target,perm,q=make_pair(X,Y,d,seed)
        best=[]
        for name,p,vals in quick(list(map(invariant,A)),list(map(invariant,B))):
            r=dict(tag=tag,k=layer,n=n,lang=lang,d=d,prep=prep,method=name,assigned=int((perm[p]==np.arange(len(p))).sum()),
                   groups=len(p),objective=float(np.mean(vals)),raw=vals[0],mid=vals[1],fine=vals[2])
            rows.append(r);pi[prep+'_'+name]=p;best.append(r['assigned'])
        print(prep,best,round(time.monotonic()-t0,1),flush=True)
        dst=Path('reports/links')/f'preparation-{tag}-{layer}-{lang}-{n}-{d}'
        with open(str(dst)+'.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        np.savez_compressed(str(dst)+'.npz',**pi)
    return rows
if __name__=='__main__':go()
