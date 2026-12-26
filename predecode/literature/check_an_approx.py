"""AN oracle. Requires full query row rank. See an-approx-design.md and an.md."""
from check_an import B, M, OUT, np, csv, json, sq, projections, weights, logits, rotary, att
from hashlib import sha256
from scipy.optimize import minimize
from scipy.linalg import helmert


def fit(A,Y,p,r):
    assert np.all(p>0.) and np.all(p<1.)
    D=Y-A+p[:,None]*A
    center=(p@D)/(p@p)
    H=D-p[:,None]*center
    if r==1:
        W=np.empty((0,A.shape[1]))
        err=H
    else:
        W=np.linalg.svd(H,full_matrices=False)[2][:r-1]
        err=H-(H@W.T)@W
    grad=2.*np.sum(err*(A-center),axis=1)
    return sq(err),grad,center,H,W


def realize(A,Q,Y,L,p,r):
    err,_,center,H,W=fit(A,Y,p,r)
    if r==1:P=p[:,None];V=center[None,:]
    else:
        J=helmert(r,full=False).T
        C=(H@W.T)/p[:,None]
        R=max(1.,2.*r*np.linalg.norm(C,axis=1).max())
        P=p[:,None]*(1./r+C@J.T/R)
        V=center+R*(J@W)
    np.testing.assert_allclose(P.sum(1),p,atol=1.e-13,rtol=0.)
    assert np.all(P>0.)
    d=Q.shape[1]
    z=L+np.log(P/(1.-p[:,None]))
    K=np.linalg.lstsq(Q,np.sqrt(d)*z,rcond=None)[0].T
    gains=(Q@K.T)/np.sqrt(d)-L
    b=np.exp(gains)
    native=(A+b@V)/(1.+b.sum(-1,keepdims=True))
    actual=sq(native-Y)
    assert abs(actual-err)<1.e-8*sq(Y-A),(err,actual)
    return actual,np.linalg.norm(K,axis=1).max(),np.linalg.norm(V,axis=1).max()


def solve(A,Q,Y,L,r):
    denom=sq(Y-A)
    def score(p):
        val,grad=fit(A,Y,p,r)[:2]
        return val/denom,grad/denom
    n=len(Q)
    q=np.linalg.svd(Q,compute_uv=False)
    assert q[-1]/q[0]>1.e-9
    uniform=fit(A,Y,np.full(n,.5),r)[0]
    starts=(.05,.5,.95)
    runs=[minimize(score,np.full(n,x),jac=True,method='L-BFGS-B',bounds=[(.0001,.9999)]*n,
                   options={'maxiter':150,'ftol':1.e-12,'gtol':1.e-10}) for x in starts]
    idx=np.argmin([run.fun for run in runs]);run=runs[idx]
    actual,kn,vn=realize(A,Q,Y,L,run.x,r)
    return dict(slots=r,sigQ=q[-1]/q[0],base=denom,uniform=uniform,
                start=starts[idx],steps=run.nit,converged=int(run.success),
                nominal=run.fun*denom,actual=actual,minp=run.x.min(),maxp=run.x.max(),kn=kn,vn=vn)


def synthetic():
    rng=np.random.default_rng(491)
    A=rng.normal(size=(11,19));Y=rng.normal(size=A.shape);Q=rng.normal(size=(11,13))
    L=rng.normal(size=(11,1));p=rng.uniform(.1,.9,len(A));g=rng.normal(size=len(A))
    for k in (1,2,4,11):
        val,grad=fit(A,Y,p,k)[:2];eps=1.e-5
        pred=g@grad
        observed=(fit(A,Y,p+eps*g,k)[0]-fit(A,Y,p-eps*g,k)[0])/(2*eps)
        assert abs(pred-observed)<1.e-6
        if k==11:assert val<1.e-20
        actual=realize(A,Q,Y,L,p,k)[0]
        print('synthetic',k,'|gradient diff|',abs(pred-observed),'|actual - predicted|',abs(actual-val))


def main():
    synthetic()
    W=weights();rows=[]
    cfg=json.loads((M/'config.json').read_bytes())
    path=B/'path-llama-validation-2-128-10-0.npy'
    print(path.name,'sha256',sha256(path.read_bytes()).hexdigest())
    x=np.load(path,mmap_mode='r')
    for sample in range(2):
        q,k,v=projections(x[9,sample],W,cfg);_,kp,vp=projections(x[7,sample],W,cfg)
        Q=rotary(q,1,cfg);K=rotary(k,1,cfg);Kp=rotary(kp,1,cfg)
        Y,_=att(logits(Q,K),v)
        C=96;sel=slice(C,127)
        K2=np.concatenate([Kp[:,:C],K[:,C:]],axis=1)
        V2=np.concatenate([vp[:,:C],v[:,C:]],axis=1)
        A,L=att(logits(Q,K2)[:,:,sel],V2)
        for g in range(3):
            flat=lambda a:a[g].reshape(-1,a.shape[-1])
            for s in (1,2,4):
                result=solve(flat(A),flat(Q[:,:,sel]),flat(Y[:,:,sel]),flat(L),s)
                rows.append(dict(sample=sample,group=g,**result))
                print(sample,g,s,'relative',result['actual']/result['base'],'steps',result['steps'],flush=True)
    with (OUT/'an-approx.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('slots, uniform/base, achieved/base, max_abs_disagreement/base, min_rel_sigma(Q), max|K|, max|V|')
    for s in (1,2,4):
        r=[a for a in rows if a['slots']==s]
        assert len(r)==6
        t=lambda k:sum(a[k] for a in r)
        print(s,t('uniform')/t('base'),t('actual')/t('base'),
              max(abs(a['actual']-a['nominal'])/a['base'] for a in r),min(a['sigQ'] for a in r),
              max(a['kn'] for a in r),max(a['vn'] for a in r))


if __name__=='__main__':main()
