"""Apply the aggregate scalar certificate on the frozen BO/BP experiments.
Use --self-test for synthetic data only. With real data supply axis folders in Muon, Ouro order.
"""
from check_bq_cap import HERE,SIG,TOL,M,IFM,ratio,pairmean,summarize,save
from pathlib import Path
import numpy as np
from scipy.special import xlogy
import json,sys,csv

PLAN=json.loads((HERE.parent/'reports/native/axis/inputs.json').read_text())
WIDTH={'muon':128256,'ouro':250624}
CORNERS={'bp':('bos','patch','bosfull','patchfull'),'bq':('zero','one','minus','round')}


def entropy(nll,top,V,e):
    pl,ph=np.exp(-nll-e),np.exp(-nll+e)
    pl=np.where(top,np.maximum(1./V,pl),pl)
    ph=np.where(top,ph,np.minimum(.5,ph))
    assert np.all(pl<=ph+1.e-10) and np.all(ph<1.)
    ph=np.maximum(pl,ph)
    k=np.floor(1./ph).clip(1,V)
    r=np.maximum(0.,1.-k*ph)
    # Minimum if y is top versus not top.
    low=np.where(top,-k*xlogy(ph,ph)-xlogy(r,r),IFM['bern'](pl))
    # Maximum subject to known top indicator for y.
    a=np.minimum(.5,np.clip(1./V,pl,ph))
    h=IFM['bern'](a)+(1.-a)*np.log(V-1.)
    w=np.maximum(0.,1.-2.*a)
    m=-2.*xlogy(a,a)-xlogy(w,w/(V-2))
    high=np.where(top,IFM['bern'](pl)+(1.-pl)*np.log(V-1.),np.where(a<=1./V,h,m))
    assert np.all(low<=high+1.e-9)
    return pl,ph,low-1.e-10,high+1.e-10


def limited(d,L,U,err,capped):
    # A minimum of linear functions is concave, so its minimum over [L,U] is at an endpoint.
    score=lambda E:pairmean(SIG*(d+E)) if capped else SIG*(d+E)
    y=np.concatenate((score(L),score(U)),axis=0)
    return np.maximum(0.,np.maximum(y.min(0),-y.max(0))-2.*err)


def endpoint(nll,top,V,corners,e):
    pl,ph,lo,hi=entropy(nll,top,V,e)
    d=corners[:,:,3]-corners[:,:,0]
    gap=np.maximum(0.,abs((d*SIG).sum(0))-8.*e)
    b=gap/(1.-pl)
    rms=np.sqrt(pl/(1.-pl))*gap
    uncapped=limited(d,lo,hi,e,False)
    capped=limited(d,lo,hi,e,True)
    req=ratio(d,lo,hi,e)
    hit=corners[:,:,1]>0
    teacher=(corners[:,:,2]>0)&~top
    xor=((hit[0]&hit[3]&teacher[1]&teacher[2])|(teacher[0]&teacher[3]&hit[1]&hit[2]))
    return dict(odds2=b>np.log(2.)+TOL,ratio125=req>1.25+TOL,ratio15=req>1.5+TOL,
                ratio2=req>2.+TOL,variance1=rms>1.+TOL,old=uncapped>TOL,
                capped=capped>TOL,xor=xor,strict=(capped>TOL)|xor)


def test():
    rng=np.random.default_rng(426)
    for V in [3,5,21,789]:
        for e in [0.,.001]:
            size=260
            p=rng.dirichlet(np.ones(V)*.5,size)
            top=p.argmax(1)==0
            keep=p[:,0]<.99
            p=p[keep];top=top[keep]
            n=-np.log(p[:,0])+rng.uniform(-e,e,len(p))
            pl,ph,l,h=entropy(n,top,V,e)
            known=-xlogy(p,p).sum(1)
            assert np.all(known>=l) and np.all(known<=h)
            a=rng.normal(size=(3,len(p),6))
            y=np.stack([a[0],a[0]+a[1],a[0]+a[2],a.sum(0)])
            norms=np.sqrt((y*y).mean(-1)+1.e-5)
            z=y@rng.normal(size=(6,V))/norms[:,:,None]
            q=np.exp(z-z.max(-1,keepdims=True));q/=q.sum(-1,keepdims=True)
            K=(p*np.log(p/q)).sum(2)+rng.uniform(-e,e,z.shape[:2])
            N=-np.log(q[:,:,0])+rng.uniform(-e,e,z.shape[:2])
            c=np.stack((N,q.argmax(2)==0,q.argmax(2)==p.argmax(1),K),axis=2)
            result=endpoint(n,top,V,c,e)
            assert not result['strict'].any()
            assert np.all((~result['ratio125'])|(norms.max(0)/norms.min(0)>1.25))
            U=(SIG[:,:,None]*z).sum(0)
            assert np.all((~result['variance1'])|(((U-(p*U).sum(1,keepdims=True))**2*p).sum(1)>1.))
            assert np.all((~result['odds2'])|(abs(U-U[:,:1]).max(1)>np.log(2.)))
    for tag in WIDTH:
        with np.load(HERE.parent/'reports/native/axis'/f'{tag}-candidate.npz') as f:
            a=dict(zip(f['labels'],f['embeddings']))
            assert np.array_equal(a['round'].astype(float)-a['one'],(a['round']-a['one']).astype(float))
            assert np.count_nonzero(a['one'])==1 and np.all((a['round']-a['one'])*a['one']==0.)
    print('Synthetic entropy, odds, scale, variance and no false additive warnings. Both prefix decompositions exact.')


def run(tag,root):
    rows=[]
    for task in ('imdb','bills','xsum'):
        with np.load(root/f'{task}.npz') as ff:
            a=ff['score'].astype(float);labels=ff['methods'].tolist()
            assert str(ff['signature'])==PLAN[task]['inputs'][tag]
        assert a.shape==(len(labels),48,91,4) and np.isfinite(a).all()
        assert np.isin(a[:,:,:,1:3],[0.,1.]).all() and len(labels)==len(set(labels))
        sc=dict(zip(labels,a))
        ref=sc['full']
        assert np.max(abs(ref[:,:,3]))<.00002
        assert np.all(ref[:,:,2]==1.)
        assert np.all((a[:,:,:,2]!=1)|(a[:,:,:,1]==ref[:,:,1]))
        mask=-np.expm1(-ref[:,:,0])>=.01
        sel=ref[mask]
        doc=np.nonzero(mask)[0]
        for group,arms in CORNERS.items():
            c=np.stack([sc[key][mask] for key in arms])
            for err in (0.,.001):
                values=endpoint(sel[:,0],sel[:,1]>0,WIDTH[tag],c,err)
                rows.extend(summarize(f'{tag}-{group}-{task}',None,err,None,doc,len(ref),values,
                                      np.random.default_rng(473526)))
    save(tag+'-aggregate',rows)


if __name__=='__main__':
    test()
    if '--self-test' not in sys.argv:
        assert len(sys.argv)==3
        run('muon',Path(sys.argv[1]));run('ouro',Path(sys.argv[2]))
