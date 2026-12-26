"""Independent recomputation of AI, frozen in experiments/35.md. No GPU."""
from pathlib import Path
import numpy as np
import csv,math

def save(name,rows):
    with open(Path("results",name+".csv"),"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def audit(root,split,n):
    p=Path(root,'codes-'+split)
    rows=list(csv.DictReader(open(p/'summary.csv')))
    assert len(rows)==1554
    pieces={};values={};items=set()
    for r in rows:
        f=r['piece']
        if f not in pieces:
            with np.load(p/f,allow_pickle=False) as data:pieces[f]=data['stats']
        j=int(r['item'])
        assert (f,j) not in items
        items.add((f,j))
        a=np.array(pieces[f][j],dtype='d')
        assert a.shape==(n,123,4) and np.isfinite(a).all()
        assert np.isin(a[:,:,:2],[0.,1.]).all() and (a[:,:,2]>=0).all() and (a[:,:,3]>-0.0005).all()
        mean=a.mean((0,1))*[100,100,1,1]
        numbers=np.array([float(r[k]) for k in ('agree','accuracy','nll','kl')])
        np.testing.assert_allclose(mean,numbers,atol=1.e-8)
        index=(r['method'],r['treatment'],int(r['k']))
        assert index not in values
        values[index]=a.mean(1)*np.array([100,100,1,1])
    assert len(items)==sum(len(z) for z in pieces.values())
    assert np.min(values[('ref','native',10)][:,0])==100
    return values

def run(root='data/aelmfp'):
    grid=[];signals=[];clock=[]
    for ds,n in [('dev',6),('test',8),('news',8)]:
        v=audit(root,ds,n)
        ref=v[('ref','native',10)]
        for k in range(6,13):
            orig=v['ref','native',k]
            np.testing.assert_allclose(v['reference','natural',k],orig,rtol=0.001,atol=.02)
            for (method,label,steps),a in v.items():
                if k!=steps:continue
                q=method.startswith('horizon-')
                target=int(method[8:]) if q else -1
                loss=(a-ref)[:,2];kl=a[:,3]
                passing=(kl.mean()<=.02 and loss.mean()<=.02)
                row=dict(split=ds,program=target,depth=k,name=label,n=n,positions=n*123,
                      agreement=a[:,0].mean(),accuracy=a[:,1].mean(),nll=a[:,2].mean(),
                      kl=kl.mean(),nll_vs_full=loss.mean(),passes=int(passing))
                grid.append(row)
                if target==k and label.startswith('states-'):
                    signals.append(dict(**row,better_nll_than_raw=int(np.sum(a[:,2]<orig[:,2])),
                                        better_kl_than_raw=int(np.sum(a[:,3]<orig[:,3]))))
        for target in range(7,13):
            for name in ('states-7','add-drift','states-1','states-2','rank1','reverse','terminal1','terminal3','individual'):
                m=np.stack([v['horizon-'+str(target),name,k] for k in range(6,13)])
                best_by_seq=m[:,:,2].argmin(0)+6
                clock.append(dict(split=ds,program=target,name=name,
                 best_nll=int(6+m[:,:,2].mean(1).argmin()),best_kl=int(6+m[:,:,3].mean(1).argmin()),
                 best_accuracy=int(6+m[:,:,1].mean(1).argmax()),nearest=int((best_by_seq==target).sum()),
                 n=n,nll_at_target=m[target-6,:,2].mean(),nll_at_10=m[4,:,2].mean()))
        print(ds,len(v),'complete records')
        for k in (8,9,10,11,12):
            rows=[r for r in signals if r['split']==ds and r['depth']==k and r['passes']]
            print(ds,k,'passed',[r['name'] for r in rows])
        for method in ('states-7','individual','reverse'):
            print(ds,method,'best nll by schedule',[r['best_nll'] for r in clock if r['split']==ds and r['name']==method])
    save('ai-messages-audit',grid);save('ai-schedule-audit',signals);save('ai-clock-audit',clock)
if __name__=='__main__':run()
