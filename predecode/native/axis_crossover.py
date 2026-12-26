"""A paired test for changing the sign of the usefulness of extra loops. See experiment 68."""
from axis_audit import PLAN,N,TAG,validate,save,interval
from pathlib import Path
import numpy as np
import sys
def series(tag,path,task,test=False,nrep=N):
    with np.load(path) as a:
        score=a['score'].astype(np.float64);labels=a['methods'].tolist()
        sha=str(a['signature'])
    if not test:assert sha==PLAN[task]['inputs'][tag]
    validate(labels,score)
    n=score.shape[1];assert (n==1 if test else n==48)
    res=[];out=[]
    for i,metric in enumerate(['nll','accuracy']):
        x=score[...,i].mean(2)*([1.,-100.][i])
        b0,b1,p0,p1=[x[labels.index(k)] for k in ('bos','bosfull','patch','patchfull')]
        u=b0-b1;v=p0-p1
        e0=b0-p0;e1=b1-p1
        assert np.allclose(e0-e1,u-v,atol=1.e-10,rtol=0.)
        obs=np.column_stack([u,-v,u-v,e0,-e1])
        rng=np.random.default_rng(128054)
        weights=rng.multinomial(n,[1/n]*n,size=nrep)/n
        boot=np.vstack([obs.mean(0),weights@obs])
        cross=int(np.sum((u>0)&(v<0)))
        reverse=int(np.sum((u<0)&(v>0)))
        print(tag,task,metric,'original, edited, interaction',np.round([u.mean(),v.mean(),(u-v).mean()],5),
            'sign change',cross,reverse,'/',n,flush=True)
        for j,testname in enumerate(('full_helps','edited_full_hurts','interaction','early_helps','late_hurts')):
            primary=i==0 and j<3
            row=dict(model=tag,data=task,n=n,metric=metric,contrast=testname,
                     primary=int(primary),flip=cross,opposite=reverse,
                     favourable=int((obs[:,j]>0).sum()),unfavourable=int((obs[:,j]<0).sum()))
            res.append(dict(**row,**interval(boot[:,j],18 if primary else 1)))
        for j in range(n):
            out.append(dict(model=tag,data=task,source=PLAN[task]['rows'][j],metric=metric,
                            original=u[j],edited=v[j],difference=u[j]-v[j],
                            flip=int(u[j]>0 and v[j]<0),opposite=int(u[j]<0 and v[j]>0)))
    return res,out
if __name__=='__main__':
    for tag in sys.argv[1:] or TAG:
        if tag=='--test':
            series('muon',Path('cache/bp-control/imdb.npz'),'imdb',True,10)
            continue
        root=Path('data')/TAG[tag]
        a=[];b=[]
        for name in ('imdb','bills','xsum'):
            rows,details=series(tag,root/(name+'.npz'),name);a+=rows;b+=details
        save('bp-'+tag+'-sign',a);save('bp-'+tag+'-sign-rows',b)
