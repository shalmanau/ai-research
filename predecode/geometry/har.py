"""Sensor example with disjoint train, calibration and query participants."""
from corpora import *
from correspond import *
import csv,math
from scipy.spatial.distance import cdist
from scipy.optimize import quadratic_assignment
from sklearn.svm import SVC
def neural(x,y):
    import torch as t
    import torch.nn as nn
    t.set_num_threads(1);t.manual_seed(82713)
    n,k=x.shape
    clf=nn.Sequential(nn.Linear(k,192),nn.BatchNorm1d(192),nn.GELU(),nn.Dropout(.35),
                      nn.Linear(192,96),nn.BatchNorm1d(96),nn.GELU(),nn.Dropout(.25),nn.Linear(96,6))
    t0=time.monotonic();optim=t.optim.AdamW(clf.parameters(),lr=.002,weight_decay=.025)
    X=t.from_numpy(x);Y=t.from_numpy(y)
    steps=52;g=t.Generator().manual_seed(411)
    for it in range(steps):
        for gr in optim.param_groups:gr['lr']=.002*(.12+.88*math.cos(it*math.pi/(2*steps))**2)
        for ix in t.randperm(n,generator=g).split(256):
            optim.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(clf(X[ix]),Y[ix])
            loss.backward();optim.step()
        if (it+1)%10==0:print('epoch',it+1,round(time.monotonic()-t0,1),flush=True)
    clf.eval()
    t.save(clf.state_dict(),'results/harmlp.pt')
    @t.inference_mode()
    def pred(z):return clf(t.from_numpy(z.copy())).argmax(-1).numpy()
    return pred
def getmaps(K,H,x,v,seed,controls=True):
    rng=np.random.default_rng(seed)
    n=len(K)
    for how in ('coarse','raw','mid','fine','both','joint'):
        series=list(algo(K,H,how,20,True))
        if how=='coarse':
            for j in (0,1,4,10):yield how+'-'+str(j),mapping(series[j][1])
        yield how,mapping(series[-1][1])
    if not controls:return
    # Scramble source graph. The true answer is intentionally changed while the assignment is held to the original coordinates.
    j=rng.permutation(n)
    yield 'scramble',mapping(next(algo(K[np.ix_(j,j)],H,'coarse',20))[1])
    yield 'degree',linear_sum_assignment(cdist(np.sort(K,1),np.sort(H,1),'sqeuclidean'))[1]
    y=np.linspace(.005,.995,41)
    yield 'marginal',linear_sum_assignment(cdist(np.quantile(x,y,axis=0).T,np.quantile(v,y,axis=0).T,'sqeuclidean'))[1]
    # Standard entropy-regularized GW iteration with common marginals.
    p=sink(1.7*seeds([K],[H])[0])
    for k in range(20):
        q=unit(K@p@H.T);p=sink(q*4,20)
    yield 'gw_scaled',mapping(p)
def folds(subjects):
    rng=np.random.default_rng(61327)
    return np.array_split(rng.permutation(np.unique(subjects)),3)
def run():
    x,y,a=array('har','train');u,b,c=array('har','test')
    assert not set(a)&set(c)
    n=x.shape[1];m=x.mean(0);d=x.std(0).clip(min=.01)
    assert len(np.unique(a))==21 and len(np.unique(c))==9 and x.shape==(7352,561)
    print('start',x.shape,u.shape,flush=True)
    svc=SVC(C=10).fit(x,y)
    mlp=neural((x-m)/d,y)
    print('trained',flush=True)
    K=corr(x);t0=time.monotonic()
    report=[];allz={};z=Path('reports/har');z.mkdir(exist_ok=True,parents=True)
    for i,holdout in enumerate(folds(c)):
        query=np.isin(c,holdout);seed=10153+i
        perm=np.random.default_rng(seed).permutation(n)
        unknown=u[:,perm];cal=unknown[~query];q=unknown[query];gold=b[query]
        H=corr(cal)
        assert not set(c[query])&set(c[~query])
        pred={};maps={}
        for name,pi in [('connected',np.argsort(perm)),('disconnected',np.arange(n))]+list(getmaps(K,H,x,cal,seed)):
            assert np.array_equal(np.sort(pi),np.arange(n))
            v=q[:,pi].copy()
            active=perm[pi]==np.arange(n)
            maps[name]=pi
            if name=='connected':assert np.array_equal(v,u[query])
            p=mlp((v-m)/d);r=svc.predict(v)
            pred[name]=np.stack([p,r])
            row=dict(fold=i,method=name,calibration=len(cal),n=len(gold),channels=n,correct_channels=int(active.sum()),NN=int((p==gold).sum()),SVM=int((r==gold).sum()))
            report.append(row)
            print(i,name,'wiring',round(100*active.mean(),2),'NN/SVM',round(100*(p==gold).mean(),2),round(100*(r==gold).mean(),2),round(time.monotonic()-t0,2),flush=True)
        for name,pi in maps.items():
            allz[name+'_'+str(i)]=np.stack([pi,perm]).astype('int16')
        # Compressed predictions keep no raw measurements. Use an arbitrary numeric participant grouping per test fold.
        np.savez_compressed(z/f'{i}.npz',gold=gold,cluster=np.unique(c[query],return_inverse=True)[1],**pred)
        with open('results/har.csv','w') as f:
            w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
        np.savez_compressed(z/'mappings.npz',**allz)
    for name in maps:
        rows=[r for r in report if r['method']==name]
        print('all',name,[round(sum(r[q] for r in rows)*100/sum(r[n_] for r in rows),2) for q,n_ in [('correct_channels','channels'),('NN','n'),('SVM','n')]],flush=True)
if __name__=='__main__':run()
