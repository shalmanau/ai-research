"""Recompute channel assignment and output scores using only archived numerical records."""
from pathlib import Path
import numpy as np,sys,csv

def audit(root,stem,expected=48,prefix=""):
    base=Path(root)
    change=np.load(base/(stem+'-combined-change.npz'))
    methods=np.load(base/(stem+'-combined-maps.npz'))
    p,Q=change['p'],change['q'].astype('d')
    n,d=Q.shape[:2];ind=np.arange(n)
    assert np.array_equal(np.sort(p),ind) and np.max(np.abs(Q@Q.swapaxes(1,2)-np.eye(d)))<2e-6
    rows=[]
    for name in sorted(k[:-4] for k in methods.files if k.endswith('-map')):
        h=methods[name+'-map'];U=methods[name+'-basis'].astype('d')
        assert np.array_equal(np.sort(h),ind) and np.max(np.abs(U@U.swapaxes(1,2)-np.eye(d)))<1e-4
        # The true and fitted block matrices have disjoint support at incorrectly routed outputs.
        ok=p[h]==ind
        e=(np.linalg.norm(U[ok]-Q[h[ok]])**2+2*d*(~ok).sum())/(n*d)
        rows.append(dict(model=stem,method=name,groups=n,exact=int(ok.sum()),error=float(e**.5)))
    record('results/'+prefix+'wiring-audit-'+stem+'.csv',rows)
    rows=[];ci=[]
    for ds in ['test','x-ru']:
        fp=base/('measured-'+stem+'-'+ds)
        data=np.load(fp.with_suffix('.npz'))
        n,T,K=data['native'].shape
        assert n==expected and T==123 and K==4
        assert (data['native'][:,:,0]==1).all()
        assert np.abs(data['oracle'][:,:,3]).max()<3e-5
        a={r['method']:r for r in csv.DictReader(open(fp.with_suffix('.csv')))}
        assert set(a)==set(data.files)
        def resample(size):
            assert n%size==0
            return np.random.default_rng(625002).integers(n//size,size=(30000,n//size))
        for k,r in a.items():
            z=data[k].astype('d')
            assert np.isfinite(z).all() and np.isin(z[:,:,:2].reshape(-1),[0.,1.]).all()
            assert z[:,:,2].min()>=0 and z[:,:,3].min()>-3e-5
            out=z.mean((0,1))*[100,100,1,1]
            assert np.max(abs(out-[float(r[j]) for j in ('agree','accuracy','nll','kl')]))<2e-7
            rows.append(dict(model=stem,dataset=ds,method=k,positions=n*T,
                equal=int(z[:,:,0].sum()),correct=int(z[:,:,1].sum()),accuracy=out[1],agree=out[0],nll=out[2],ppl=float(np.exp(out[2])),kl=out[3]))
        for side in ['sber','news']:
            method=side+'-refine'
            for ctrl in ['native','broken',side+'-polar',side+'-pca_signs',side+'-oracle_pca',side+'-oracle_polar']:
                v=(data[method].astype('d')-data[ctrl].astype('d')).mean(1)*np.array([100,100,1,1])
                for size in (1,4):
                    estimates=v.reshape(n//size,size,4).mean(1)[resample(size)].mean(1)
                    conf=np.quantile(estimates,[.025,.975],axis=0)
                    for i,key in enumerate(('agree','accuracy','nll','kl')):
                        ci.append(dict(model=stem,dataset=ds,method=method,control=ctrl,cluster=size,metric=key,
                                  effect=v[:,i].mean(),low=conf[0,i],high=conf[1,i]))
    record('results/'+prefix+'output-audit-'+stem+'.csv',rows)
    record('results/'+prefix+'output-intervals-'+stem+'.csv',ci)
    print(stem,len(rows),'output rows and',len(ci),'paired intervals',flush=True)
def record(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':audit(*sys.argv[1:3])
