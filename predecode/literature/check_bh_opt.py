"""Finite dynamic proposal trees. Check backward verification, exact law, and the cost bounds."""
import numpy as np
from check_bh import ceiling,tightened
from check_bh_random import common_lp,solve,speed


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
            a[x]=min(b[x],a[y]*p[x])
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
            if y>=N:
                d=0.
            else:
                x=slice(2*y+1,2*y+3)
                d=a[x].sum()
            assert b[y]-d>1.e-15
            rho=(a[y]-d)/(b[y]-d)
            assert -1.e-8<=rho<=1.+1.e-8
            out[y]+=reach*rho
            if y<N and rho>1.e-13:
                # The additional token is produced exactly at this prefix.
                residual=a[y]*p[x]-a[x]
                assert np.min(residual)>-1.e-10 and residual.sum()>0.
                bonus[x]+=reach*rho*residual/residual.sum()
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


def adaptive_lp(p,q,cost):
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
        z[[y,M+par]]=(1.,-q[y]);ub.append(z)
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


def truth(p,q,cost):
    M=len(p);N=M//2
    assert M==len(q)
    k=(M+1).bit_length()-2
    local=np.minimum(p[1:],q[1:]).reshape(-1,2).sum(1)
    negative=np.maximum(0.,1.-p[1:]/q[1:])
    alt=(p[1:]*negative).reshape(-1,2).sum(1)/np.maximum(1.-local,1.e-15)
    reduced=np.where(local<=cost,alt,local)
    assert (reduced<=local+1.e-8).all()
    full,_,_=flows(p,q,np.ones(N))
    a=full[1:N]@local[1:]
    d=full[1:N]@reduced[1:]
    prior=local[0]
    return ceiling(prior,a,cost),tightened(prior,d,cost)


def random_test(rng,k):
    N=2**k-1
    p=edges(rng.uniform(.005,.995,N))
    q=edges(rng.uniform(.005,.995,N))
    c=rng.uniform(.5,1.)
    optimum,rates=adaptive_lp(p,q,c)
    u,v=truth(p,q,c)
    assert optimum<=min(u,v)+1.e-8 and v<=max(1.,u)+1.e-8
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
    est=np.asarray(w)@speed(np.array(rx),s,c)
    assert abs(est-a.sum()/(1.+c*h.sum()))<1.e-10
    assert est<=optimum+1.e-7
    return max(e1,e2,e3),u-min(u,v),min(u,v)-optimum


def demo():
    p=edges(np.full(3,.7));q=edges(np.full(3,.95));c=.8
    rates=[]
    for c1,c2 in [(0,0),(0,1),(1,0),(1,1),(.5,.5)]:
        a,b,h=flows(p,q,np.array([1.,c1,c2]))
        rates.append(a.sum()/(1.+c*h.sum()))
    assert max(rates[:-1])<1.<rates[-1]
    peak,adapt=adaptive_lp(p,q,c)
    u,v=truth(p,q,c)
    print("deterministic 00,01,10,11 and half",np.round(rates,9))
    print("best adaptive",peak,"continuation probabilities",adapt,"ceilings",u,v)
    assert rates[-1]<peak<=v+1.e-10 and v<=u+1.e-10
    rng=np.random.default_rng(591864)
    obs=np.array([random_test(rng,k) for k in range(1,6) for _ in range(24)])
    print("LP",len(obs),"path laws",3*len(obs),"max full prefix error",obs[:,0].max(),
         "max tightening",obs[:,1].max(),"min slack",obs[:,2].min())


if __name__=="__main__":
    demo()
