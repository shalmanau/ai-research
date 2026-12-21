"""One-pass changes in the external facts; linear readout of intermediate box."""
from transfer import load
from experiment import t,np,pd,ROOT,T,N,SEEDS,slots,take,pairs,sample,rng,ans
def probe(x,y,z):
    x,z=x.double(),z.double()
    p=x-x.mean(0)
    q=t.nn.functional.one_hot(y,N).double()
    c=p.T@p
    w=t.linalg.solve(c+0.001*c.diag().mean()*t.eye(c.shape[0]),p.T@(q-q.mean(0)))
    return ((z-x.mean(0))@w+q.mean(0)).argmax(1)

@t.no_grad()
def run():
    s,a,b,c,y=pairs()
    sx,mx=sample(2048,rng(9088))
    sxbox=take(mx[:,0],sx)
    zbox=take(a[:,0],s)
    aa=slots(a)
    mixes=[slots(t.stack((b[:,0],a[:,1]),dim=1)),slots(t.stack((a[:,0],b[:,1]),dim=1))]
    rows=[]
    for seed in SEEDS:
        for mode in ('base','noise','swap'):
            net=load(seed,mode)
            hx=net.traj(sx,mx)
            h=net.traj(s,a)
            for k in range(1,T+1):
                u=probe(hx[k],sxbox,h[k])
                rec=dict(seed=seed,mode=mode,step=k,decode=(u==zbox).float().mean().item())
                for m,target,label in zip(mixes,[1,2],['first','second']):
                    pred=net.finish(net.step(h[k-1],m),a,k)
                    rec[label]=(pred==y[:,target]).float().mean().item()
                    rec[label+'_own']=(pred==y[:,0]).float().mean().item()
                rows.append(rec)
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'timing.csv',index=False)
    return df
if __name__=='__main__':
    d=run()
    print(d.groupby(['mode','step'])[['first','second','decode']].mean().round(3))
