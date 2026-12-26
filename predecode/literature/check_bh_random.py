"""Choose one common random draft length law on calibration prompts, test on held-out P draws."""
import argparse
import warnings
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from scipy.sparse import coo_matrix
from check_bh import archive,NAMES,CYCLES,TAGS,save

def solve(cost,ub,b,eq,d):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message=".*Unrecognized options detected.*",category=OptimizeWarning)
        out=linprog(cost,A_ub=ub,b_ub=b,A_eq=eq,b_eq=d,bounds=(0,None),method="highs",
                    options=dict(threads=1,primal_feasibility_tolerance=1.e-8,dual_feasibility_tolerance=1.e-8))
    assert out.success, out.message
    return out


def ratios(ell):
    return np.exp(np.clip(np.cumsum(ell,axis=-1),-650.,650.))


def common_lp(R,c):
    # t=1/(1+c sum s), u=t s and h=t min(1,min_{k<=i}(s_k R_k)).
    assert R.ndim==2 and (R>0).all() and c>0
    n,m=R.shape
    # column 0=t, columns 1...m=u, then n*m auxiliary h.
    R=np.clip(R,1.e-8,1.e6)
    count=1+m+n*m
    aux=np.arange(1+m,count)
    unit=1+np.arange(m)
    i=np.arange(n*m)
    cost=np.zeros(count)
    cost[0]=-1.
    cost[aux]=-1./n
    eq=np.zeros((2,count))
    eq[0,0]=1.
    eq[0,unit]=c
    eq[1,:2]=[1.,-1.]
    pred=np.where(i%m,aux-1,0)
    # h_i <= R_i u_i, h_i <= h_{i-1}, u_i <= u_{i-1} (i>=2)
    row=np.concatenate([i,i,i+n*m,i+n*m,2*n*m+unit[1:]-2,2*n*m+unit[1:]-2])
    col=np.concatenate([aux,1+i%m,aux,pred,unit[1:],unit[:-1]])
    val=np.concatenate([np.ones(n*m),-R.ravel(),np.ones(n*m),-np.ones(n*m),np.ones(m-1),-np.ones(m-1)])
    k=2*n*m+m-1
    ub=coo_matrix((val,(row,col)),shape=(k,count)).tocsr()
    out=solve(cost,ub,np.zeros(k),eq,[1.,0.])
    s=out.x[unit]/out.x[0]
    assert abs(s[0]-1.)<1.e-6 and np.max(np.diff(s),initial=0.)<1.e-6
    s=np.minimum.accumulate(np.clip(s,0.,1.));s[0]=1.
    optimum=-out.fun
    assert abs(speed(R,s,c).mean()-optimum)<2.e-5
    return np.round(s,6),optimum


def lengths(R):
    return 1.+np.cumsum(np.minimum.accumulate(np.minimum(1.,R),axis=-1),axis=-1)


def speed(R,s,c,scheme="joint"):
    assert len(s)==R.shape[-1] and s[0]==1. and (s>=0).all() and (np.diff(s)<=1.e-9).all()
    if scheme=="mixture":
        return ((lengths(R)@(-np.diff(np.r_[s,0.])))
                /(1.+c*s.sum()))
    accept=np.minimum.accumulate(np.minimum(1.,s*R),axis=-1).sum(-1)
    extra=1.-s[np.flatnonzero(s)[-1]] if scheme=="charged" else 0.
    return (1.+accept)/(1.+c*(s.sum()+extra))


def train(R,c):
    fixed_mean=lengths(R).mean(0)/(1.+c*np.arange(1,R.shape[-1]+1))
    fixed_h=1+int(np.flatnonzero(fixed_mean>=fixed_mean.max()-1.e-9)[0])
    fixed=(np.arange(R.shape[-1])<fixed_h).astype("d")
    a,opt2=common_lp(R[:,:2],c)
    both=np.zeros_like(fixed)
    both[:2]=a
    s,opt=common_lp(R,c)
    assert opt+2.e-5>=max(fixed_mean.max(),opt2)
    return fixed,both,s


def synthetic():
    # Proposal survival 0.5 is already enough to beat all deterministic policies in this case.
    p,q=.7,.95
    R=np.array([[q/p,q*q/(p*p)],[q/p,q*(1-q)/(p*(1-p))],
               [(1-q)/(1-p),q*(1-q)/(p*(1-p))],[(1-q)/(1-p),(1-q)**2/(1-p)**2]])
    R=np.repeat(R,[49,21,21,9],axis=0)
    c=.8
    fixed,both,s=train(R,c)
    print("binary example",fixed,both,s,"mean",speed(R,fixed,c).mean(),speed(R,s,c).mean(),
          "half",speed(R,np.array([1.,.5]),c).mean(),"mixture",speed(R,s,c,"mixture").mean())
    assert speed(R,s,c).mean()>1. and speed(R,fixed,c).mean()<1.
    # Check every breakpoint when maximum length is 2 and a dense grid when it is 3.
    rng=np.random.default_rng(90743)
    worst=0.
    for _ in range(24):
        c=rng.uniform(.25,.95)
        R=ratios(rng.normal(size=(64,3)))
        cutoff=np.minimum(1.,R[:,0])/R[:,1]
        cand=np.r_[0.,1.,cutoff[cutoff<1.]]
        direct=max(speed(R[:,:2],np.array([1.,v]),c).mean() for v in cand)
        s,primal=common_lp(R[:,:2],c)
        worst=max(abs(primal-direct),worst)
        assert abs(primal-direct)<1.e-7
        fixed,both,many=train(R,c)
        grid=np.linspace(0,1,16)
        direct=max(speed(R,np.array([1.,x,y]),c).mean() for x in grid for y in grid if x>=y)
        assert speed(R,many,c).mean()>=direct-2.e-6
        assert (speed(R,many,c)>=speed(R,many,c,"mixture")-1.e-8).all()
    print("24 random LP and grid tests, max gap at 2",worst)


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
        calib=trainR[:,j].reshape(-1,32)
        test=testR[:,j]
        fixed,both,s=train(calib,c)
        values={}
        for name,policy,scheme in [("fixed",fixed,"joint"),("both",both,"joint"),("joint",s,"joint"),
                                   ("mixture",s,"mixture"),("charged",s,"charged")]:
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
            q=.025/(16 if name in ("joint","delta") else 1)
            lo,hi=np.quantile(draw@x.reshape(-1),[q,1-q])
            qa=.025/(32 if name in ("joint","delta") else 1)
            lo_joint,hi_joint=np.quantile(draw@x.reshape(-1),[qa,1.-qa])
            results.append(dict(method=key,c=c,policy=name,test=pooled,lo=lo,hi=hi,tail=q,
                                lo_joint=lo_joint,hi_joint=hi_joint))
            for i,tag in enumerate(TAGS):
                by_tag.append(dict(method=key,c=c,policy=name,tag=tag,test=x[i].mean()))
        success=all(v["lo"]>float(v["policy"]=="joint") for v in results
                    if v["method"]==key and v["policy"] in ("joint","delta")) and values["delta"].mean()>=.02
        print(key,"success",success,"H",round(s.sum(),5),
              {nm:round(float(v.mean()),6) for nm,v in values.items()},flush=True)
    save("bh-random-tables",tables);save("bh-random-tests",results);save("bh-random-domains",by_tag)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",nargs="?")
    args=p.parse_args()
    synthetic()
    if args.root:
        fit(args.root)
