"""Interchange between independent models, with and without a learned linear map."""
from experiment import ROOT,N,SEEDS,Model,ans,sample,pairs,take,rng,t,np,pd

def load(seed,mode='base'):
    net=Model()
    with np.load(ROOT/'weights.npz') as path:
        net.load_state_dict({k:t.from_numpy(path[f'{seed}_{mode}_{k}']) for k in net.state_dict()})
    return net.eval()

def align(rows,x,y):
    # Force rows[i,x[i]] to take value y[i], preserving each permutation.
    i=t.arange(len(rows))
    oldidx=rows.argsort(dim=1)[i,y]
    old=rows[i,x].clone()
    rows[i,x]=y
    rows[i,oldidx]=old
    assert t.equal(take(rows,x),y)
    assert (rows.sort(dim=1).values==t.arange(N)).all()

def calibration(n=2048):
    g=rng(9812)
    s,m=sample(n,g)
    _,r=sample(n,g)
    same_box=r.clone()
    same_prize=r.clone()
    align(same_box[:,0],s,take(m[:,0],s))
    align(same_prize[:,1],take(r[:,0],s),ans(s,m))
    assert t.equal(ans(s,same_prize),ans(s,m))
    return s,m,{'identical':m,'person':r,'box':same_box,'prize':same_prize}

def translate(x,y,z):
    # Centered ridge, diagonal 0.001 times the mean feature variance.
    x,y,z=x.double(),y.double(),z.double()
    p=x-x.mean(0)
    q=y-y.mean(0)
    c=p.T@p
    W=t.linalg.solve(c+0.001*c.diag().mean()*t.eye(c.shape[0]),p.T@q)
    return ((z-x.mean(0))@W+y.mean(0)).float()

@t.no_grad()
def run():
    s,a,b,_,labels=pairs()
    sx,dx,rx=calibration()
    rows=[]
    for i,j in zip(SEEDS,list(SEEDS)[1:]+[SEEDS[0]]):
        rec,don=load(i),load(j)
        test=don.traj(s,b)
        fit=don.traj(sx,dx)
        tgt={k:rec.traj(sx,v) for k,v in rx.items()}
        for k in range(1,5):
            cond={'direct':test[k],'mean':tgt['identical'][k].mean(0).expand_as(test[k])}
            for key,vals in tgt.items():
                cond[key]=translate(fit[k],vals[k],test[k])
            for key,x in cond.items():
                y=rec.finish(x,a,k)
                p=(labels==y[:,None]).float().mean(0).numpy()
                rows.append([i,j,k,key,*p,1-p.sum()])
    d=pd.DataFrame(rows,columns='seed donor step method aa ba ab bb ca other'.split())
    d.to_csv(ROOT/'transfer.csv',index=False)
    return d

if __name__=='__main__':
    print(run().groupby(['step','method'])[['aa','ba','bb']].mean().round(3))
