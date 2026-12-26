"""Finite dynamic proposal trees. Check backward verification, exact law, and the cost bounds."""
import numpy as np
from check_bh import NAMES,CYCLES,TAGS,archive,save,before
from check_bh_opt import adaptive_lp
import argparse
from check_bh_random import ratios,train,solve,speed


def effective(R):
    return np.minimum(before(R),R)


def edges(p0):
    return np.concatenate([[1.],np.stack([p0,1.-p0],axis=1).reshape(-1)])


def flows(p,q,rate):
    # Binary heap numbering. Nodes 1,...,M-1 are children; 0 is the root.
    M=len(p);N=M//2
    assert len(rate)==N and rate[0]==1
    a=np.ones(M);b=a.copy();c=a.copy()
    for y in range(N):
        c[y]=rate[y]*b[y]
        for x in [2*y+1,2*y+2]:
            b[x]=q[x]*c[y]
            a[x]=min(b[x],min(a[y],c[y])*p[x])
    c[N:]=0.
    return a,b,c


def exhaustive(p,q,rate):
    # Enumerate every possible proposal and every backtracking test, without sampling.
    M=len(p);N=M//2
    a,b,c=flows(p,q,rate)
    out=np.zeros(M)
    bonus=np.zeros(M)
    for leaf in range(1,M):
        reach=b[leaf]-c[leaf]
        y=leaf
        while reach>1.e-13:
            if y==leaf:
                # The final candidate requires no q distribution for the next word.
                rho=max(0.,a[y]-c[y])/(b[y]-c[y])
                if y<N:
                    ix=slice(2*y+1,2*y+3)
                    bonus[ix]+=reach*rho*p[ix]
            else:
                ix=slice(2*y+1,2*y+3)
                # The internal next probabilities have been stored during drafting.
                d=a[ix].sum()
                rho=(min(a[y],c[y])-d)/(c[y]-d)
                if rho>1.e-13:
                    residual=min(a[y],c[y])*p[ix]-a[ix]
                    assert residual.min()>-1.e-10 and residual.sum()>0.
                    bonus[ix]+=reach*rho*residual/residual.sum()
            assert -1.e-8<=rho<=1.+1.e-8
            out[y]+=reach*rho
            if y==0:
                assert abs(rho-1.)<1.e-7
                break
            reach*=1.-rho
            y=(y-1)//2
    assert abs(out.sum()-1.)<1.e-10
    # Probability of accepting every prefix and probability of reaching it after the bonus.
    accepted=out.copy()
    for y in range(N-1,-1,-1):
        accepted[y]+=accepted[2*y+1:2*y+3].sum()
    assert abs(accepted-a).max()<1.e-10
    full=np.ones(M)
    restart=bonus.copy()
    for i in range(1,M):
        par=(i-1)//2
        full[i]=full[par]*p[i]
        restart[i]+=restart[par]*p[i]
    # At maximum depth the extra token is sampled from P itself.
    err=np.max(abs(restart+accepted-full))
    assert err<1.e-10
    return err


def bare_lp(p,q,cost):
    M=len(p);N=M//2
    # columns accepted mass at each vertex and proposal expansion mass at each parent.
    # Root acceptance and expansion are the scaling variable t. Costs include the verification.
    objective=np.r_[-np.ones(M),np.zeros(N)]
    eq=np.zeros((2,M+N))
    eq[0,0]=1.
    eq[0,M:]=cost
    eq[1,[0,M]]=(1.,-1.)
    ub=[]
    for y in range(1,M):
        par=(y-1)//2
        z=np.zeros_like(objective)
        z[[y,par]]=(1.,-p[y]);ub.append(z)
        z=np.zeros_like(objective)
        z[[y,M+par]]=(1.,-min(p[y],q[y]));ub.append(z)
        if y<N:
            z=np.zeros_like(objective)
            z[[M+y,M+par]]=(1.,-q[y]);ub.append(z)
    ans=solve(objective,np.array(ub),np.zeros(len(ub)),eq,[1.,0.])
    expanded=ans.x[M:]/ans.x[0]
    available=np.r_[1.,expanded[(np.arange(1,N)-1)//2]*q[1:N]]
    rates=np.clip(np.divide(expanded,available,out=np.zeros(N),where=available>1.e-14),0.,1.)
    rates[0]=1.
    a,b,h=flows(p,q,rates)
    best=a.sum()/(1.+cost*h.sum())
    assert abs(best+ans.fun)<1.e-7
    return best,rates


def random_test(rng,k):
    N=2**k-1
    p=edges(rng.uniform(.005,.995,N))
    q=edges(rng.uniform(.005,.995,N))
    c=rng.uniform(.5,1.)
    optimum,rates=bare_lp(p,q,c)
    u,_=adaptive_lp(p,q,c)
    assert optimum<=u+1.e-7
    e1=exhaustive(p,q,rates)
    e2=exhaustive(p,q,np.r_[1.,rng.random(N-1)])
    e3=exhaustive(p,q,np.r_[1.,rng.integers(0,2,size=N-1)])
    # Compare exact accepted masses with importance identities on every P path.
    s=np.r_[1.,np.sort(rng.random(k-1))[::-1]]
    rr=s/np.r_[1.,s[:-1]]
    depth=np.floor(np.log2(np.arange(1,N+1))).astype(int)
    a,_,h=flows(p,q,rr[depth])
    assert abs(h.sum()-s.sum())<1.e-10
    w=[];rx=[]
    for leaf in range(N,len(p)):
        seq=[];t=leaf
        while t>0:
            seq.append(t);t=(t-1)//2
        seq=seq[::-1]
        w.append(p[seq].prod());rx.append(np.cumprod(q[seq]/p[seq]))
    R=np.array(rx)
    est=np.asarray(w)@speed(effective(R),s,c)
    assert (speed(R,s,c,"mixture")<=speed(effective(R),s,c)+1.e-8).all() and (speed(effective(R),s,c)<=speed(R,s,c)+1.e-8).all()
    assert abs(est-a.sum()/(1.+c*h.sum()))<1.e-10
    assert est<=optimum+1.e-7
    return max(e1,e2,e3),u-optimum


def synthetic():
    p=edges(np.array([.7,.91,.91]));q=edges(np.full(3,.95));c=.8
    rates=[]
    for c1,c2 in [(0,0),(0,1),(1,0),(1,1),(.5,.5)]:
        a,b,h=flows(p,q,np.array([1.,c1,c2]))
        rates.append(a.sum()/(1.+c*h.sum()))
    assert max(rates[:-1])<1.<rates[-1]
    peak,adapt=bare_lp(p,q,c)
    u,_=adaptive_lp(p,q,c)
    print("deterministic 00,01,10,11 and half",np.round(rates,9))
    print("best adaptive",peak,"continuation probabilities",adapt,"free",u)
    assert rates[-1]<peak<=u+1.e-10
    rng=np.random.default_rng(550912)
    obs=np.array([random_test(rng,k) for k in range(1,6) for _ in range(24)])
    print("LP",len(obs),"path laws",3*len(obs),"max full prefix error",obs[:,0].max(),
         "max cost of no lookahead",obs[:,1].max())


def fit(root):
    data=np.stack([archive(root,tag)[0] for tag in TAGS])
    assert data.shape==(3,len(NAMES),48,4,32)
    trainR=ratios(data[:,:,:24])
    testR=ratios(data[:,:,24:])
    rng=np.random.default_rng(461726)
    n=40000
    draw=rng.multinomial(24,[1./24]*24,size=(n,3)).reshape(n,-1)/72
    tables=[];results=[];by_tag=[]
    for j,key in enumerate(NAMES[1:],1):
        c=CYCLES[j]/10
        calib=effective(trainR[:,j].reshape(-1,32))
        test=effective(testR[:,j])
        fixed,both,s=train(calib,c)
        values={}
        for name,policy,scheme in [("fixed",fixed,"joint"),("both",both,"joint"),("joint",s,"joint"),
                                   ("mixture",s,"mixture")]:
            x=speed(test,policy,c,scheme)
            values[name]=x.mean(-1)
            row=dict(method=key,c=c,policy=name,H_mean=policy.sum(),support=int(np.flatnonzero(policy)[-1])+1,
                     calibration=speed(calib,policy,c,scheme).mean(),test=x.mean())
            row.update({f"s{k+1}":v for k,v in enumerate(policy)})
            tables.append(row)
        values.update(delta=values["joint"]-values["fixed"],
                     law_delta=values["joint"]-values["mixture"])
        for name,x in values.items():
            pooled=x.mean()
            q=.025/(32 if name in ("joint","delta") else 1)
            lo,hi=np.quantile(draw@x.reshape(-1),[q,1-q])
            results.append(dict(method=key,c=c,policy=name,test=pooled,lo=lo,hi=hi,tail=q))
            for i,tag in enumerate(TAGS):
                by_tag.append(dict(method=key,c=c,policy=name,tag=tag,test=x[i].mean()))
        success=all(v["lo"]>float(v["policy"]=="joint") for v in results
                    if v["method"]==key and v["policy"] in ("joint","delta")) and values["delta"].mean()>=.02
        print(key,"success",success,"H",round(s.sum(),5),
              {nm:round(float(v.mean()),6) for nm,v in values.items()},flush=True)
    save("bh-bare-tables",tables);save("bh-bare-tests",results);save("bh-bare-domains",by_tag)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?")
    args=p.parse_args()
    synthetic()
    if args.root:
        fit(args.root)
