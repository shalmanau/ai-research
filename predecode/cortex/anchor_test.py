"""Interventions on one iteration of group alignment. Only the diagnostic controller knows the answer."""
from recover import *
def case(tag,k,n=48,d=4,seed=713424):
    rng=np.random.default_rng(seed)
    x=get(tag,'wiki',k,n);y=get(tag,'sber',k,n)
    g=x.shape[-1]//d;perm=rng.permutation(g);q=rot(g,d,rng)
    y=hidden_transform(y,perm,q)
    a=summarize(x,d);b=summarize(y,d)
    pairs=[(transform(i,d),transform(j,d)) for i,j in zip(a[0],b[0])]
    p,c,_=propose(pairs)
    A,B=[list(k) for k in zip(*[(x[-1],y[-1]) for x,y in pairs[:2]])]
    return A,B,p,c,perm,q
def trial(first_tag,k,rows,stress):
    A,B,p,c,perm,q=case(first_tag,k)
    n=len(p);r=np.arange(n);d=q.shape[-1]
    ti=time.monotonic()
    def save(name,it,h,I,J,V,s,nxt,phase,step=0):
        hits=(perm[J]==I);success=(perm[nxt]==r)
        area=(V[hits]*q[J[hits]]).sum((1,2))/d
        missing=~np.isin(r,I)
        rows.append(dict(name=name,model=first_tag,layer=k,phase=phase,step=step,repeat=it,aim=h,
            n=n,anchor=len(I),initial=hits.sum(),sign_agreement=np.abs(area.sum())/len(I),
            magnitude=np.abs(area).sum()/len(I),mean_score=s[r,nxt].mean(),
            hits=success.sum(),outside_correct=success[missing].sum(),outside_n=int(missing.sum())))
    if not stress:
        init=c.argsort()[-32:];j0=p[init]
        base,w=oriented(A,B,init,j0)
        ref,_=spread(A,B,init,j0,base)
        rng=np.random.default_rng(69249)
        z=-tobit(rng,32)
        h=perm[j0]==init
        flip=np.ones(32,'f');flip[rng.choice(np.flatnonzero(h),int(h.sum()//2),replace=False)]=-1.
        opts={'normal':base,'global':-base,'random-sign':base*z[:,None,None],
              'half-of-good':base*flip[:,None,None],'random-frame':rot(32,d,rng)}
        for name,val in opts.items():
            C=c.copy();P=p.copy();m=32
            for j in range(6):
                I=C.argsort()[-m:];J=P[I]
                V=val if j==0 else oriented(A,B,I,J)[0]
                s,_=spread(A,B,I,J,V)
                if j==0 and name in ('normal','global'):assert np.array_equal(s,ref)
                new=mapping(s)
                save(name,0,int(h.sum()),I,J,V,s,new,'real',j)
                if m>=n and np.array_equal(new,P):break
                C=s[r,new]+.5*margin(s,new);m=min(n,m*2);P=new
            print('effect',first_tag,k,name,rows[-1]['hits'],len(rows),round(time.monotonic()-ti,1),flush=True)
            write(rows,'results/anchor-causal.csv')
        return
    rng=np.random.default_rng(245671)
    inv=np.argsort(perm)
    for it in range(5):
        I=rng.choice(n,32,replace=False)
        bad=rng.choice(np.flatnonzero(~np.isin(perm,I)),32,replace=False)
        bogus=rot(32,d,rng)
        for h in range(0,33,4):
            J=bad.copy();J[:h]=inv[I[:h]]
            assert len(np.unique(J))==32 and (perm[J]==I).sum()==h
            relayV,_=oriented(A,B,I,J)
            truth=bogus.copy();truth[:h]=q[J[:h]]
            for name,V in [('estimated',relayV),('true-on-good',truth),('random-frame',bogus)]:
                s,_=spread(A,B,I,J,V);new=mapping(s)
                save(name,it,h,I,J,V,s,new,'assigned')
        print('curve',first_tag,k,it,round(time.monotonic()-ti,1),len(rows),flush=True)
        write(rows,'results/anchor-curve.csv')
def tobit(rng,n):return (2*rng.integers(0,2,n)-1).astype('f')
if __name__=='__main__':
    for stress in [False,True]:
        rows=[]
        for tag,k in [('sm',16),('q05',12),('q05',20)]:trial(tag,k,rows,stress)
