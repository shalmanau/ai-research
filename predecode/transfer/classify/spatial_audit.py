"""Audit exact directed assignment and learned tensor layouts without rerunning training."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import math,csv,itertools,numpy as np,sys,json
from scipy.stats import beta,binomtest
from spatial import OUT,address,symmetries
from energy import write
def read(n):
    with (OUT/n).open() as f:return list(csv.DictReader(f))
def binomial(x):
    k=int(x.sum());n=len(x);p=k/n
    lo=0. if k==0 else beta.ppf(.025,k,n-k+1)
    hi=1. if k==n else beta.ppf(.975,k+1,n-k)
    return dict(correct=k,groups=n,estimate=100*p,lo=100*lo,hi=100*hi)
def compare(a,b,rng):
    # The paired difference is in {-1,0,1}. Drawing its three counts is exactly equivalent to a row bootstrap.
    diff=a.astype(float)-b.astype(float)
    counts=np.bincount((diff+1).astype(int),minlength=3)
    sample=rng.multinomial(len(a),counts/len(a),size=20000)
    gains=(sample[:,2]-sample[:,0])*100/len(a)
    lo,hi=np.percentile(gains,[2.5,97.5])
    p=binomtest(int(counts[-1]),int(counts[-1]+counts[0])).pvalue if counts[-1]+counts[0] else 1.
    return dict(difference=100*diff.mean(),lo=lo,hi=hi,wins=counts[-1],losses=counts[0],p=p)
def mapping(p,c):
    out=np.arange(1<<p.shape[1])[None];bits=np.zeros((len(p),out.shape[1]),dtype=int)
    for i in range(p.shape[1]):
        k=p[:,i,None];mask=c[np.arange(len(p)),p[:,i]][:,None]
        bits|=(((out>>i)&1)^mask)<<k
    return bits

def audit():
    effects=[];observed=[];timing=[];rng=np.random.default_rng(774214)
    raw=read('spatial.csv')
    for task in ('cifar100','cifar','svhn','fashion'):
        for mode in ('pixel','patch'):
            with np.load(OUT/f'spatial-{task}-{mode}.npz') as f:
                rows,p,c,out,info,times=[f[k] for k in ('rows','permutations','signs','learned','verify','times')]
            L=10 if mode=='pixel' else 8
            n=len(rows);fmt=math.factorial(L)*(1<<L)
            assert np.unique(rows).size==17*n
            assert np.all(np.sort(p,1)==np.arange(L))
            assert np.isin(c,[0,1]).all() and c.shape==p.shape==(n,L)
            actual=mapping(p,c);symm=symmetries(L//2)
            assert (out[:,:,1]%8==0).all() and (out[:,:,1]<=fmt).all()
            assert (out[:,:,0]<=info[:,:,-1]).all()
            assert np.array_equal(out[:,:,0]==info[:,:,-1],info[:,:,2])
            assert np.all(out[:,:,-2]==sum(math.comb(L,j)*2**j for j in range(1+L//2)))
            assert np.all(out[:,:,-1]==sum(math.comb(L,j)*(1<<(L-1)) for j in range(1,1+L//2)))
            assert int(times[:,0].sum())==n
            time=dict(task=task,mode=mode,groups=n,cpu_ms=times[:,1].sum()/n,elapsed_ms=times[:,2].sum()/n)
            answers={}
            for j,k in enumerate((1,4,16)):
                entry=out[:,j]
                ix=np.stack([address(q[2:2+L],q[2+L:2+2*L]) for q in entry])
                restored=np.take_along_axis(actual,ix,axis=1)
                exact=(restored[:,None,:]==symm[None,:,:]).all(-1).any(-1)
                assert np.array_equal(exact,info[:,j,0])
                correct=exact&(out[:,j,1]==8)
                match=next(r for r in raw if r['task']==task and r['mode']==mode and int(r['examples'])==k)
                assert np.isclose(float(match['strict']),100*correct.mean())
                for name,x in [('geometry',exact),('unique_geometry',correct),('true_among_minima',entry[:,0]==info[:,j,-1])]:
                    observed.append(dict(task=task,mode=mode,examples=k,method='dp',metric=name,**binomial(x)))
                answers[k]=exact
                print(task,mode,k,int(correct.sum()),n,round(100*correct.mean(),3))
            if task!='cifar100':
                with np.load(OUT/f'photo-{task}-{mode}.npz') as f:
                    assert np.array_equal(f['rows'],rows) and np.array_equal(f['signs'],c)
                    assert np.array_equal(f['permutations'],p)
                    directed=f['directed']
                    gap=f['gaps']
                    assert np.isfinite(gap).all() and gap.min()>=-1.e-9
                time['min_directed_gap']=float(gap.min())
                with np.load(OUT/f'arrange-{task}-{mode}.npz') as f:tests={name:f[name] for name in f.files}
                assert np.array_equal(tests['dp'][:,1],answers[16])
                assert np.array_equal(tests['directed'][:,0],directed[:,1])
                for name,x in tests.items():
                    count=1 if name.startswith('dp1') else 16
                    for j,metric in enumerate(('full','geometry','order')):
                        if name=='dp' and j==1:continue
                        observed.append(dict(task=task,mode=mode,examples=count,method=name,metric=metric,**binomial(x[:,j])))
                    if name.startswith('dp') or name=='unadjusted':continue
                    for a,b,j,metric in [('dp',name,1,'geometry'),('directed',name,0,'full'),('dp-position',name,0,'full')]:
                        if a==b:continue
                        effects.append(dict(task=task,mode=mode,left=a,right=b,metric=metric,
                                            **compare(tests[a][:,j],tests[b][:,j],rng)))
            else:time['min_directed_gap']=np.nan
            timing.append(time)
    write(effects,'spatial_effects.csv');write(observed,'spatial_estimates.csv');write(timing,'spatial_timing.csv')
    print('verified',len(observed),'estimates',len(effects),'effects')
if __name__=='__main__':audit()
