"""Model transfer with only covariance summaries on independent samples."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'geometry'))
from correspond import *
import csv,os
from scipy.spatial.distance import cdist
BASE=Path('cache/cortex')
def get(model,lang,k,n=None,offset=0):
    src=np.load(BASE/f'{model}-{lang}-{k}-{offset}.npy',mmap_mode='r')
    return src[:n].astype('f')
def preproc(z,pre='raw',start=4):
    x=z[:,start:].copy()
    if pre=='diff':x=x[:,1:]-x[:,:-1]
    if pre=='deblock':x-=x.mean(1,keepdims=True)
    if pre=='rms':x/=np.sqrt((x*x).mean(2,keepdims=True)).clip(min=1e-8)
    x=x.reshape(-1,x.shape[-1])
    if pre=='clip':
        x=x.clip(*np.quantile(x,[.01,.99],axis=0)).astype('f')
    if pre=='normal':x=empirical(x)
    return x
def summary(A,B):
    a=unit(A);b=unit(B)
    return round(float((a*b).mean()),4)
def maps(X,Y,methods,trace=False):
    K,H=corr(X),corr(Y)
    for name in methods:
        if name=='order-stat':
            z=linear_sum_assignment(cdist(np.sort(K,1),np.sort(H,1),'sqeuclidean'))[1]
        elif name=='univariate':
            def stats(x):
                m=x.mean(0);s=x.std(0).clip(min=1.e-7)
                y=np.quantile(x,[.01,.05,.15,.25,.5,.75,.85,.95,.99],axis=0)
                return empirical(np.vstack((m,s,y,(y-m)/s,m/s)).T)
            z=linear_sum_assignment(cdist(stats(X),stats(Y),'sqeuclidean'))[1]
        else:
            for i,p in algo(K,H,name,steps=20,trace=trace):
                if i<20 and i in (0,1,4,10):yield name+'-'+str(i),mapping(p)
            z=mapping(p)
        yield name,z
def entry(model,lang,k,n,methods,pre='raw',other=None,src='wiki',offset=0,seed=866417):
    tic=time.monotonic()
    X=get(model,src,k)
    if lang=='split':
        assert len(X)>=2*n
        Y=X[-n:];X=X[:n]
    else:
        X=X[:n];Y=get(other or model,lang,k,n,offset)
    assert len(X)==len(Y)==n
    p=np.random.default_rng(seed+k+100*n).permutation(X.shape[-1])
    A=preproc(X,pre);B=preproc(Y[:,:,p],pre)
    # Only for diagnostics after establishing the hidden permutation.
    kg=corr(A);kh=corr(B)
    cp=summary(kg,kh[np.ix_(np.argsort(p),np.argsort(p))])
    print(model,lang,k,n,pre,cp,flush=True)
    out={}
    for name,z in maps(A,B,methods,True):
        assert np.array_equal(np.sort(z),np.arange(len(z)))
        acc=int((p[z]==np.arange(len(z))).sum())
        merit=summary(kg,kh[np.ix_(z,z)])
        print('method',name,acc,len(z),merit,round(time.monotonic()-tic,2),flush=True)
        out[name]=z
        yield dict(model=model,other=other or model,source=src,target=lang,layer=k,blocks=n,pre=pre,
              method=name,n=len(z),correct=acc,accuracy=round(100*acc/len(z),3),correlation=cp,merit=merit),dict(**out,hidden=p)
def trial(tag,listjobs):
    base=Path('reports/cortex');base.mkdir(exist_ok=True,parents=True)
    out=[]
    for i,job in enumerate(listjobs):
        for row,d in entry(**job):
            out.append(dict(job=i,**row))
            np.savez_compressed(base/f'{tag}-{i}.npz',**{k:v.astype('int16') for k,v in d.items()})
            with open(f'results/{tag}.csv','w') as f:
                w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':
    lang=sys.argv[1]
    n=24 if lang=='split' else 48
    trial('cortexpilot'+lang,[dict(model='q05',lang=lang,k=k,n=n,methods=['univariate','order-stat','coarse','mid','raw','fine']) for k in (12,4,20)])
