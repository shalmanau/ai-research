"""Rotationally invariant per-edge scalar descriptors and multi-channel updates."""
from match import *
from frames import *
from readjust import normalized_blocks
def unitvec(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-10)
def invdesc(A,source,rich=True):
    n=len(A[0]);i=np.arange(n)
    out={}
    for j,a in enumerate(A):
        out['f'+str(j)]=invariant(a)
        for k,b in enumerate(A[:j]):
            def dot(A,B):return (A*B).sum((2,3))
            val=dot(a,b)
            out['cos'+str(k)+str(j)]=val/(invariant(a)*invariant(b)).clip(min=1e-16)
            out['dot'+str(k)+str(j)]=np.sign(val)*np.sqrt(abs(val))
    if not rich:return out
    mu=unitvec(source[1]);sk=unitvec(source[3])
    for key,v in [('m',mu),('s',sk)]:
        for j,a in enumerate(A):
            out[key+str(j)]=np.einsum('ip,ijpq,jq->ij',v,a,v,optimize=True)
    for j,a in enumerate(A):
        w,U=np.linalg.eigh(a[i,i])
        z=U[:,:,-1]
        r=np.einsum('ip,ijpq->ijq',z,a,optimize=True)
        s=np.einsum('iq,ip->iqp',z,z)
        k=np.einsum('ijq,jq->ij',r,z,optimize=True)
        out['axis'+str(j)]=np.abs(k)
        out['projection'+str(j)]=np.linalg.norm(r,axis=-1)
        out['rest'+str(j)]=np.maximum((a*a).sum((2,3))-(r*r).sum(2)-(r*r).sum(2).T+k*k,0.)**.5
        out['top'+str(j)]=np.linalg.svd(a,compute_uv=False)[:,:,0]
    return out
def sets():
    for key in ('f','s','m','axis','projection','rest','top'):
        yield key,[key+str(j) for j in range(3)]
    for key in ('dot','cos'):yield key,[key+a for a in ('01','02','12')]
    yield 'inv',['f0','f1','f2','cos01','cos02','cos12']
    yield 'means',['f0','f1','f2','m0','m1','m2']
    yield 'pca',['f0','f1','f2','axis0','axis1','axis2']
def candidates(X,Y,steps=20):
    a={k:standardize(z) for k,z in X.items()};b={k:standardize(z) for k,z in Y.items()}
    keys=list(a)
    truth=dict(zip(keys,seeds([X[k] for k in keys],[Y[k] for k in keys])))
    def one(names,prior):
        P=sink(prior)
        for it in range(steps):
            z=sum(normscore(a[k]@P@b[k].T) for k in names)/len(names)
            P=sink((z+.42*prior)*min(4,2+it*.5))
        return mapping(P)
    for key,names in sets():
        p=unit(sum(truth[k] for k in names))
        yield key,one(names,p)
        if key in ['f','s','m','top','rest','cos','dot']:
            for k in names:
                yield k,one([k],truth[k])
                if key=='f':yield k+'-combined',one([k],p)
def score(X,Y,p,reps=('f0','f1','f2')):
    return float(np.mean([(standardize(X[k])*standardize(Y[k][np.ix_(p,p)])).sum(1).mean() for k in reps]))
def trial(tag='sm',lang='sber',layer=16,n=48,d=4,seed=713424):
    t0=time.monotonic();x=preproc(get(tag,'wiki',layer,n));y=preproc(get(tag,lang,layer,n))
    A,B,source,target,perm,q=make_pair(x,y,d,seed)
    X,Y=invdesc(A,source),invdesc(B,target)
    rows=[];pi={}
    for name,p in [('coarse',align(A,B)[0]),*candidates(X,Y)]:
        val=score(X,Y,p)
        r=dict(tag=tag,k=layer,n=n,lang=lang,d=d,method=name,assigned=int((perm[p]==np.arange(len(p))).sum()),groups=len(p),objective=val)
        rows.append(r);pi[name]=p
        print(name,r['assigned'],round(val,4),round(time.monotonic()-t0,1),flush=True)
    dst=Path('reports/links')/f'invariants-{tag}-{layer}-{lang}-{n}-{d}'
    with open(str(dst)+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    np.savez_compressed(str(dst)+'.npz',**pi)
    return rows
if __name__=='__main__':trial()
