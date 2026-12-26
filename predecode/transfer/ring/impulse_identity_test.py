"""Independent FP64 checks of the row-fiber identity on a causal, shared recurrent decoder."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from pathlib import Path
import csv
D=32
DEST=Path('results/ring/impulse/equiv')

def norm(x):return x/np.sqrt(1.e-6+np.square(x).mean(-1,keepdims=True))
def make(rng,tied):
    matrices=[rng.normal(size=s)/np.sqrt(s[1])*.6 for s in [(D,D)]*4+[(40,D),(40,D),(D,40)]]
    if tied:
        for i in (3,6):matrices[i][1]=-2*matrices[i][0]
    return matrices
def roll(weights,h,change,cycles):
    q,k,v,o,gate,up,down=weights
    U=up.copy();U[0]+=change
    states=[h];table=[]
    for cycle in range(cycles):
        y=norm(h)
        alpha=((y@q.T)@(y@k.T).T)/np.sqrt(D)
        alpha[np.triu_indices(len(y),1)]=-np.inf
        alpha=np.exp(alpha-alpha.max(-1,keepdims=True))
        alpha/=alpha.sum(-1,keepdims=True)
        h=h+(alpha@(y@v.T))@o.T;states.append(h)
        x=norm(h);a=x@gate.T;a=a/(1.+np.exp(-a))
        table.append(x*a[:,:1])
        h=h+(a*(x@U.T))@down.T;states.append(h)
    return np.stack(states),np.concatenate(table)
def simulate(seed):
    rng=np.random.default_rng(seed)
    tied=make(rng,True);plain=make(rng,False)
    x=rng.normal(size=(4,D));x[:,1]=-2*x[:,0]
    v=np.eye(D)[0]*.5;u=np.eye(D)[1]*-.25
    a,F=roll(tied,x,v,8);b,_=roll(tied,x,u,8)
    paired=np.abs(a-b).max()
    assert paired<1.e-11 and np.abs(F@(u-v)).max()<1.e-11
    # Match only position zero. It has no parents to its right.
    x[1:,1]=rng.normal(size=3)
    c,H=roll(tied,x,v,8);d,_=roll(tied,x,u,8)
    single=np.abs(c[:,0]-d[:,0]).max()
    rest=np.abs(c[:,1:]-d[:,1:]).max()
    assert single<1.e-11 and rest>1.e-6
    # Exact nullspace transfer on an arbitrary rank-deficient trajectory.
    e,G=roll(plain,x,v,3)
    _,_,vt=np.linalg.svd(G,full_matrices=True);r=np.linalg.matrix_rank(G)
    a=rng.normal(size=D);a=vt[r:].T@(vt[r:]@a)
    repro,_=roll(plain,x,v+a,3)
    null=np.abs(e-repro).max()
    assert null<1.e-11 and np.linalg.norm(a)>.1
    # Recover the one-coordinate projection errors by a generic least-squares solver.
    target=G@v
    err=0.
    for j in range(1,D):
        col=G[:,j]
        delta=np.linalg.lstsq(col[:,None],target,rcond=None)[0][0]
        real=np.square(col*delta-target).sum()/np.square(target).sum()
        theory=1-(col@target)**2/((col@col)*(target@target))
        err=max(err,abs(real-theory))
    assert err<1.e-11
    return dict(seed=seed,tied=paired,first=single,others=rest,rank=r,kernel=null,least_squares=err)

if __name__=='__main__':
    rows=[simulate(i) for i in range(811,875)]
    DEST.mkdir(exist_ok=True,parents=True)
    with (DEST/'identity.csv').open('w') as f:
        c=csv.DictWriter(f,fieldnames=rows[0]);c.writeheader();c.writerows(rows)
    print('ranges',{key:(min(x[key] for x in rows),max(x[key] for x in rows)) for key in rows[0]})

