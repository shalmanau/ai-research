"""One donor state, eight counterfactual prize tables per person."""
from transfer import align,load,calibration,translate
from experiment import t,np,pd,ROOT,N,SEEDS,sample,rng,ans,take

def suite(exclude):
    sx,mx,rx=calibration(4096 if exclude else 2048)
    if exclude:
        keep=t.where(sx%4!=take(mx[:,0],sx)%4)[0][:2048]
        sx,mx=sx[keep],mx[keep]
        rx={k:v[keep] for k,v in rx.items()}
    g=rng(38916+int(exclude))
    s,b=sample(8192,g)
    if exclude:
        keep=t.where(s%4==take(b[:,0],s)%4)[0][:1024]
        s,b=s[keep],b[keep]
    else:s,b=s[:1024],b[:1024]
    _,a=sample(len(s),g)
    assert len(s)==1024 and len(sx)==2048
    aa=a.repeat_interleave(N,0)
    aa[:,1]=(aa[:,1]+t.arange(N).repeat(len(s))[:,None])%N
    labels=take(aa[:,1],take(b[:,0],s).repeat_interleave(N)).reshape(-1,N)
    assert (labels.sort(1).values==t.arange(N)).all()
    return sx,mx,rx,s,b,aa,labels

@t.no_grad()
def run():
    rows=[]
    for excluded in [False,True]:
        sx,mx,rx,s,b,aa,labels=suite(excluded)
        target=ans(s,b)[:,None]
        for i,j in zip(SEEDS,list(SEEDS)[1:]+[SEEDS[0]]):
            rec,don=load(i),load(j)
            h=don.traj(s,b)[3]
            x=don.traj(sx,mx)[3]
            mapped={'direct':h}
            for key,mat in rx.items():
                mapped[key]=translate(x,rec.traj(sx,mat)[3],h)
            for key,u in mapped.items():
                pred=rec.finish(u.repeat_interleave(N,dim=0),aa,3).reshape(-1,N)
                by_box=(pred==labels).all(1)
                by_prize=(pred==target).all(1)
                assert not (by_box & by_prize).any()
                rows.append(dict(excluded=int(excluded),seed=i,donor=j,method=key,n=len(s),
                          box=int(by_box.sum()),prize=int(by_prize.sum()),neither=int((~(by_box|by_prize)).sum())))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'rotate.csv',index=False)
    return df
if __name__=='__main__':
    d=run()
    print((d.groupby(['excluded','method'])[['box','prize','neither']].mean()/10.24).round(2))
