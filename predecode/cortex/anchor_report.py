"""Audit the entire set of first-step interventions and compare final token-level behavior."""
import csv,sys
from pathlib import Path
import numpy as np
def read(name):return list(csv.DictReader(open(name)))
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def curve():
    rows=read('results/anchor-curve.csv')
    assert len(rows)==405
    cuts=read('results/anchor-causal.csv')
    out=[];signs=[]
    for tag,k in [('sm',16),('q05',12),('q05',20)]:
        def get(table,name):
            vs=[r for r in table if r['model']==tag and r['layer']==str(k) and r['name']==name]
            assert vs
            return vs
        for name in ['normal','global','random-sign','half-of-good','random-frame']:
            data=get(cuts,name)
            if name=='global':
                for a,b in zip(get(cuts,'normal'),data):assert a['mean_score']==b['mean_score'] and a['hits']==b['hits']
            assert list(range(len(data)))==[int(r['step']) for r in data]
            r=data[0]
            signs.append(dict(model=tag,layer=k,variant=name,true=r['initial'],n=r['n'],sign=r['sign_agreement'],
                         magnitude=r['magnitude'],after_once=r['hits'],final=data[-1]['hits'],steps=len(data)))
        for name in ['estimated','true-on-good','random-frame']:
            src=get(rows,name);assert len(src)==45
            for number in range(0,33,4):
                sel=[r for r in src if int(r['aim'])==number]
                assert sorted(int(r['repeat']) for r in sel)==list(range(5))
                assert all(int(r['initial'])==number for r in sel)
                x=np.array([int(r['hits']) for r in sel]);n=int(sel[0]['n'])
                off=np.array([int(r['outside_correct']) for r in sel])
                assert all(int(r['anchor'])==32 for r in sel)
                out.append(dict(model=tag,layer=k,variant=name,correct_of_32=number,n=n,
                       mean_correct=x.mean(),min_correct=x.min(),max_correct=x.max(),mean_pct=100*x.mean()/n,
                       times_95=int((x>=.95*n).sum()),times_all=int((x==n).sum()),outside_pct=100*off.mean()/(n-32),
                       sign=float(np.mean([float(r['sign_agreement']) for r in sel]))))
            print(tag,k,name,[(r['correct_of_32'],r['mean_correct'],r['times_95']) for r in out[-9:]])
    save('results/anchor-threshold.csv',out)
    save('results/anchor-ablate.csv',signs)
def language():
    p=Path('reports/links/sm-cascade-sber-48-16-4-713424')
    val=np.load(str(p)+'-change.npz');sol=np.load(str(p)+'-maps.npz')
    original=np.load('data/lms/sm-combined-change.npz')
    for key in ('p','q'):assert np.array_equal(val[key],original[key])
    codes=sol['cascade-map'];R=sol['cascade-basis']
    assert np.array_equal(val['p'][codes],np.arange(len(codes)))
    assert np.max(np.abs(R@R.transpose(0,2,1)-np.eye(4)))<1.e-4
    error=np.sqrt(np.mean((R.astype('d')-val['q'][codes])**2)*4)
    print('all 240 groups, frame error',error)
    out=[];pairs=[]
    for text in ['x-ru','test']:
        z=np.load('results/native-ae-sm-'+text+'.npz')
        baseline=np.load('data/lms/measured-sm-'+text+'.npz')
        assert z['native'].shape==(48,123,4)
        assert np.array_equal(z['native'],baseline['native'])
        methods={'cascade':z['cascade'],**{k:baseline[k] for k in baseline.files}}
        for name,q in methods.items():
            assert np.isin(q[:,:,:2],[0.,1.]).all() and np.isfinite(q).all()
            assert q[:,:,3].min()>-3.e-5 and q[:,:,2].min()>=0
            stats=q.astype('d').mean((0,1))*[100,100,1,1]
            out.append(dict(text=text,name=name,positions=q.shape[0]*q.shape[1],same=int(q[:,:,0].sum()),correct=int(q[:,:,1].sum()),
                 agree=stats[0],accuracy=stats[1],nll=stats[2],kl=stats[3]))
            if name=='cascade':continue
            for g in (1,4,8):
                mat=(methods['cascade'].astype('d')-q).reshape(48//g,-1,4).mean(1)*np.array([100,100,1.,1.])
                rng=np.random.default_rng(41333)
                n=len(mat)
                draws=rng.integers(n,size=(30000,n))
                low,high=np.quantile(mat[draws].mean(1),[.025,.975],axis=0)
                for idx,metric in enumerate(['agree','accuracy','nll','kl']):
                    pairs.append(dict(text=text,reference=name,group=g,metric=metric,delta=mat[:,idx].mean(),lo=low[idx],hi=high[idx]))
    save('results/ae-measured.csv',out);save('results/ae-paired.csv',pairs)
    print('verified',len(out),len(pairs))
if __name__=='__main__':
    curve()
    if 'language' in sys.argv:language()
