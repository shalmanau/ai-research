"""RMSNorm geometry check. No learned parameters or extra model inference."""
import os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['MKL_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from itertools import product
from scipy.special import xlogy
from scipy.optimize import linprog
import csv,sys,json,types,runpy

HERE=Path(__file__).resolve().parent
IFM=runpy.run_path(str(HERE.parent/'ifmtest'/'confirm-pair.py'))
M=IFM['MODULE']
SIG=np.array([1.,-1.,-1.,1.])[:,None]
I,J=np.triu_indices(4,1)
TOL=1.e-7


def save(name,items):
    with (HERE/f'bq-{name}.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=items[0]);out.writeheader();out.writerows(items)


def pairmean(x):
    return .5*(x[I]+x[J])


def scalar(alo,ahi):
    return np.maximum(0.,np.maximum(alo.min(0),-ahi.max(0)))


def bound(alo,ahi,blo,bhi):
    """Minimum L-infinity distance with 0<=alpha_i<=.5 and sum=1.
    The minimum linear functional equals the mean of the two smallest scores.
    Its slope changes only at intersections of two original lines.
    """
    base=scalar(alo,ahi)
    alternative=scalar(pairmean(blo),pairmean(bhi))
    best=np.maximum(scalar(pairmean(alo),pairmean(ahi)),alternative)
    for a,b in product([alo,-ahi],[blo,-bhi]):
        slopes=a-b
        for i,j in zip(I,J):
            den=slopes[i]-slopes[j]
            t=np.divide(b[j]-b[i],den,out=np.zeros_like(den),where=den!=0.)
            t=np.clip(t,0.,1.)
            best=np.maximum(best,pairmean(t*a+(1.-t)*b).min(0))
    # Keep baseline scalar in row 0, as required by confirm-pair's wrapper.
    return np.stack((base,alternative,best))


score=IFM['score']
enhanced=types.FunctionType(score.__code__,dict(score.__globals__,distance=bound),score.__name__,score.__defaults__)


def direct(alo,ahi,blo,bhi):
    # LP over the original 4x4 vertices with group sum at most .5 for each of the 4 groups.
    x=np.array([z for a,b,c,d in zip(alo,ahi,blo,bhi) for z in product([a,b],[c,d])])
    C=np.zeros(17);C[-1]=1.
    A=np.vstack([np.column_stack([np.r_[x.T,-x.T],-np.ones(4)]),
                 np.column_stack([np.repeat(np.eye(4),4,1),np.zeros(4)])])
    B=np.r_[np.zeros(4),np.full(4,.5)]
    out=linprog(C,A_ub=A,b_ub=B,A_eq=np.array([[1.]*16+[0.]]),b_eq=[1.],method='highs',
                options={'threads':1})
    assert out.success
    return out.fun


def ratio(d,e0,e1,err,unc=0.):
    # Lower bound on max/min normalization denominators under hidden additivity.
    # Absolute metric errors <=err on K and N, entropy in [e0-unc,e1+unc].
    many=np.maximum(abs(d+e0-unc).sum(0),abs(d+e1+unc).sum(0))+8.*err
    gap=np.maximum(0.,abs((d*SIG).sum(0))-8.*err)
    return 1.+2.*gap/np.maximum(1.e-30,many-gap)


def selfcheck():
    from scipy.optimize import OptimizeWarning
    import warnings
    warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options detected.*')
    rng=np.random.default_rng(74661)
    centers=rng.normal(size=(2,4,50));w=rng.random((2,4,50))*.4
    x,y=centers-w;a,b=centers+w
    distances=bound(x,a,y,b)[2]
    lp=np.array([direct(*v) for v in zip(x.T,a.T,y.T,b.T)])
    assert abs(distances-lp).max()<2.e-8
    for m in (3,7,128):
        x=rng.normal(size=(3,400,m))
        h=np.stack((x[0],x[0]+x[1],x[0]+x[2],x.sum(0)))
        norm=np.sqrt((h*h).mean(-1)+1.e-5)
        v=h/norm[:,:,None]
        assert (norm/norm.sum(0)).max()<.5
        a,b=(SIG[:,:,None]*(v@rng.normal(size=(m,2)))).transpose(2,0,1)
        assert np.max(bound(a,a,b,b)[2])<1.e-9
        entropy=rng.uniform(0.,10.,size=a.shape[1])
        d=SIG*a-entropy
        r=ratio(d,entropy,entropy,0.)
        assert np.all(r<=norm.max(0)/norm.min(0)+1.e-8)
        approx=d+rng.uniform(-.002,.002,size=d.shape)
        lower=ratio(approx,entropy-.1,entropy+.3,.001)
        assert np.all(lower<=r+1.e-8)
    print('50 LP direct checks max discrepancy',max(abs(distances-lp)),
          '1200 hidden additive tables, no false rejections',flush=True)


def summarize(name,d,err,t,doc,n,values,rng):
    draws=rng.multinomial(n,[1/n]*n,20000)
    total=draws@np.bincount(doc,minlength=n)
    rows=[]
    for key,indicator in values.items():
        numbers=np.bincount(doc,weights=indicator,minlength=n)
        low24,lo,hi,high24=np.quantile(draws@numbers/total,[.025/24,.025,.975,1.-.025/24])
        rows.append(dict(group=name,err=err,metric=key,n=len(doc),yes=int(indicator.sum()),
                         positive_docs=int((numbers>0).sum()),rate=indicator.mean(),lo=lo,hi=hi,
                         lo24=low24,hi24=high24,drop0=indicator[doc>0].mean()))
    print(name,err,len(doc),{k:int(v.sum()) for k,v in values.items()},flush=True)
    return rows


def ifm(root):
    M['VERIFY']['verify'](root)
    temp=json.loads((root/'temperature.json').read_text())
    rows=[];rng=np.random.default_rng(473526)
    for key in M['TAGS']:
        with np.load(root/(key+'.npz'),allow_pickle=False) as rec:
            sc=dict(zip(rec['methods'].tolist(),rec['stats'].astype('d')))
        result,_=M['entropy'](key,sc,temp)
        E,r=result
        teacher=sc['full4'];t=teacher[...,2]
        use=(-np.expm1(-t))>=.01
        doc=np.nonzero(use)[0]
        truth=teacher[...,1][use].astype(bool)
        corners=np.stack([sc[label][use] for label in M['CORNERS']])
        temps={i:(temp[q]['inv'],sc[q+'_T'][...,2][use]) for i,q in enumerate(M['CORNERS']) if q in temp}
        for err in (0.,.001):
            args=(E[use],r*err,t[use],truth,corners,temps,250623,err,4)
            x,y,z,xor,ok=score(*args)
            _,yc,zc,_,other=enhanced(*args)
            assert np.array_equal(ok,other)
            d=corners[:,:,3]-corners[:,:,2]
            alo,ahi=IFM['projection'](d,err,E[use],r*err,np.exp(-t[use]-err),np.exp(-t[use]+err))
            xc=scalar(pairmean(alo),pairmean(ahi))
            zc=np.maximum(xc,zc)
            assert np.all(zc>=z-1.e-8) and np.all(xc>=x-1.e-8)
            need=ratio(d,E[use],E[use],err,r*err)
            values={'old':z>TOL,'cap_scalar':xc>TOL,'cap_top':yc>TOL,'cap_joint':zc>TOL,
                    'extra':(zc>TOL)&(z<=TOL),'cap_joint_11':zc>np.log(1.1),'cap_joint_2':zc>np.log(2.),
                    'ratio125':need>1.25+TOL,'ratio15':need>1.5+TOL,'ratio2':need>2.+TOL}
            rows.extend(summarize(key,d,err,t,doc,len(t),values,rng))
    save('ifm-capped',rows)


if __name__=='__main__':
    selfcheck()
    if len(sys.argv)>1:ifm(Path(sys.argv[1]))
