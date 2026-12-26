"""Fresh unlabelled independent image groups. Physical signed coordinate changes and alternatives."""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','CLASSIFY_THREADS'):os.environ[var]='1'
from pathlib import Path
import math,csv,hashlib,time,numpy as np,sys,json
from scipy.optimize import linear_sum_assignment
from directed import precision,blocks,assignment
from energy import OUT,write
from run import patches,image_file
FRAMES=('patch','pixel')
TASKS=('fashion','cifar','svhn')
def samples(task):
    pool=image_file(task,'train')[0]
    split=np.random.default_rng(6145).permutation(len(pool))[2048:]
    keep=split[np.random.default_rng(1147).permutation(len(split))[:4096]]
    train=patches(pool[keep]).numpy()
    test=patches(image_file(task,'test')[0]).numpy()
    return train,test
def format_values(x,mode):
    if mode=='patch':return x
    if mode!='pixel':raise KeyError(mode)
    return x.reshape(len(x),16,16,2,2,-1).transpose(0,1,3,2,4,5).reshape(len(x),1024,-1)
def moments(x):
    """x has shape groups,16,sites,channels. Each group yields ordered pair moments for every bit."""
    b,m,n,c=x.shape
    L=n.bit_length()-1;assert n==1<<L
    out=np.ones((b,L,c*2+1,c*2+1),dtype=np.float64)
    x=x.reshape(b*m,n,c).astype('float32')/127.5-1
    for j in range(L):
        y=blocks(x,j).reshape(b,m*(n//2),2*c).astype(float)
        mean=y.mean(1)
        out[:,j,:-1,:-1]=(y.transpose(0,2,1)@y)/y.shape[1]
        out[:,j,-1,:-1]=mean;out[:,j,:-1,-1]=mean
    return out
def swaps(x):
    c=(x.shape[-1]-1)//2
    ix=np.r_[np.arange(c,2*c),np.arange(c),2*c]
    return x[...,ix,:][...,:,ix]
def means(M):return M[...,:-1,-1]
def covariances(M):
    mu=means(M);return M[...,:-1,:-1]-mu[...,None,:]*mu[...,:,None]
def correlations(M):
    C=covariances(M)
    sd=np.sqrt(np.diagonal(C,axis1=-2,axis2=-1).clip(min=1e-8))
    return C/(sd[...,None,:]*sd[...,:,None])
def profile(M):
    d=np.diagonal(M,axis1=-2,axis2=-1)[...,:-1]
    c=d.shape[-1]//2
    a=d[...,:c]+d[...,c:]-2*np.diagonal(M[...,:c,c:2*c],axis1=-2,axis2=-1)
    return np.log(np.maximum(a,0)+1e-6)
def metric(M,scale=None,diag=False):
    if scale is None:return precision(M,False)
    C=covariances(M);mu=means(M);d=C.shape[-1]
    if diag:C=C*np.eye(d)
    ridge=np.trace(C,axis1=-2,axis2=-1).mean()*scale/d
    A=C+ridge*np.eye(d)
    b=np.concatenate([np.broadcast_to(np.eye(d),A.shape),-mu[:,:,None]],-1)
    return b.transpose(0,2,1)@np.linalg.solve(A,b)
def lda_init(X):
    """Same 4,096 references as the moment template, split into 256 unlabeled groups."""
    ix=np.triu_indices(X.shape[-1]);ix=ix[0][:-1],ix[1][:-1]
    a=np.concatenate([X,swaps(X)],1)
    a=a[:,:,ix[0],ix[1]]
    mu=a.mean(0);Z=(a-mu).reshape(-1,a.shape[-1])
    C=Z.T@Z/len(Z)
    V=np.maximum(np.diag(C),1e-10)
    fitted={}
    for name,lamb in [('diag-lda',None),('lda',.1),('lda-low',.005)]:
        Q=C+lamb*np.diag(V) if lamb is not None else np.diag(V)
        weight=np.linalg.solve(Q,mu.T).T
        fitted[name]=(weight,-.5*(weight*mu).sum(1))
    return ix,fitted
def ldas(Y,model):
    ix,fits=model
    a=Y[:,:,ix[0],ix[1]]
    out={}
    for name,(w,b) in fits.items():
        C=-(w@a.transpose(0,2,1)+b[None,:,None])
        out[name]=np.split(C,2,axis=1)
    return out
def squared(X,Y):
    x=X.reshape(len(X),-1);y=Y.reshape(Y.shape[0],Y.shape[1],-1)
    return (x*x).sum(1)[None,:,None]+(y*y).sum(2)[:,None,:]-2*x@y.transpose(0,2,1)
def bank(X):
    Z=X.mean(0)
    return dict(directed=metric(Z),diagonal=metric(Z,.001,True),regular=metric(Z,.1)),Z,lda_init(X)
def score(Y,model):
    kernels,Z,fits=model;flipped=swaps(Y)
    scores={}
    for name,W in kernels.items():
        scores[name]=[np.einsum('aij,nbij->nab',W,q,optimize=True) for q in (Y,flipped)]
    for name,f in (('means',means),('moments',lambda a:a),('correlation',correlations)):
        scores[name]=[squared(f(Z),f(q)) for q in (Y,flipped)]
    C=squared(profile(Z),profile(Y))
    forward,reverse=scores['means']
    scores['profile-sign']=[C+(forward>reverse)*1.,C+(forward<=reverse)*1.]
    scores.update(ldas(Y,fits))
    return scores
def index(permutation,sign):
    """At observed address t, bit j corresponds to source bit permutation[j], xor sign there."""
    L=len(permutation);t=np.arange(1<<L);source=np.zeros_like(t)
    for j,a in enumerate(permutation):source|=(((t>>j)&1)^sign[a])<<a
    return source
def inverse(order,sign):
    n=len(order);z=np.arange(1<<n);t=np.zeros_like(z)
    for i,b in enumerate(order):t|=(((z>>i)&1)^sign[i])<<b
    return t
def gap(C,F,R,a):
    alias=np.arange(len(C))
    best=C[alias,a].sum()
    delta=np.abs(F-R)[alias,a].min()
    for i,b in enumerate(a):
        Q=C.copy();Q[i,b]=np.inf
        val=Q[alias,assignment(Q)].sum()-best
        delta=min(delta,val)
    return delta/max(1.,np.abs(C).max())
def orient(first,second):
    C=np.minimum(first,second)
    a=assignment(C)
    sign=(first>second)[np.arange(len(C)),a].astype(int)
    return a,sign
def evaluate(task,mode,train,test):
    train=format_values(train,mode);test=format_values(test,mode)
    L=test.shape[1].bit_length()-1;sites=1<<L
    refs=np.concatenate([moments(part.reshape(-1,16,*part.shape[1:])) for part in np.array_split(train,16)])
    model=bank(refs)
    if mode=='patch':
        with np.load(OUT/f'{task}_directed.npz') as prev:assert np.allclose(model[1],prev['prior'],atol=1.e-8)
    rng=np.random.default_rng(184065)
    n=len(test)//17
    rows=rng.permutation(len(test))[:17*n].reshape(n,17)
    assert np.unique(rows).size==17*n
    permutations=np.stack([rng.permutation(L) for _ in range(n)])
    original=rng.integers(2,size=(n,L))
    results={};truth=[];labels=[];delta=[]
    evidence=[];costs=[]
    tic=time.monotonic()
    for step in range(0,n,16):
        group=rows[step:step+16]
        perm=permutations[step:step+len(group)];sign=original[step:step+len(group)]
        mapping=np.stack([index(p,c) for p,c in zip(perm,sign)])
        raw=test[group]
        # The estimator receives physically reordered, unlabeled values, with the 17th item held back.
        corrupted=np.take_along_axis(raw,mapping[:,None,:,None],axis=2)
        Y=moments(corrupted[:,:16])
        scores=score(Y,model)
        evidence.append(Y)
        if step==0:
            baseline=score(moments(raw[:,:16]),model)
            for name,(a,b) in baseline.items():
                for j,p in enumerate(perm):
                    direction=sign[j,p].astype(bool)
                    assert np.allclose(scores[name][0][j],np.where(direction[None],b[j][:,p],a[j][:,p]),atol=1.e-6)
        for name,(U,V) in scores.items():
            items=results.setdefault(name,[])
            for j,(f,r) in enumerate(zip(U,V)):
                order,orientation=orient(f,r)
                recovered=perm[j,order]==np.arange(L)
                signed=recovered&(orientation==sign[j])
                dif=orientation^sign[j]
                H,VV=np.split(dif,2)
                mirrored=np.all(H==H[0]) and np.all(VV==VV[0])
                restored=corrupted[j,16,inverse(order,orientation)]
                equal=np.array_equal(restored,raw[j,16])
                if signed.all():assert equal
                items.append([recovered.all(),signed.all(),recovered.mean(),signed.mean(),recovered.all() and mirrored,
                              equal,(recovered&(orientation==sign[j]))[:L//2].all(),
                              (recovered&(orientation==sign[j]))[L//2:].all()])
                if name=='directed':delta.append(gap(np.minimum(f,r),f,r,order))
    arrays={name:np.asarray(v,dtype=float) for name,v in results.items()}
    keys=['order','full','bits','signed_bits','up_to_reflection','restored','horizontal','vertical']
    np.savez_compressed(OUT/f'photo-{task}-{mode}.npz',**arrays,fields=keys,rows=rows,permutations=permutations,
                        signs=original,gaps=np.asarray(delta),reference=model[1],observation=np.concatenate(evidence))
    print(task,mode,n,'groups, time',round(time.monotonic()-tic,1),'min gap',min(delta),flush=True)
    stats=[]
    for name,a in arrays.items():
        row=dict(task=task,mode=mode,method=name,groups=n,**dict(zip(keys,100*a.mean(0))))
        stats.append(row)
        print(name,round(row['order'],2),round(row['full'],2),round(row['up_to_reflection'],2),flush=True)
    return stats
if __name__=='__main__':
    rows=[]
    for task in sys.argv[1:] or TASKS:
        ref,te=samples(task)
        for mode in FRAMES:
            rows.extend(evaluate(task,mode,ref,te));write(rows,'photo.csv')
