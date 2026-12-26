"""Audit BD independently of the model: 33-point selection, 9x9 sweep, timing, intervals."""
import json,csv,sys
from pathlib import Path
import numpy as np
O=.49609375
LEVELS=(-64.,-56.,-48.,-40.,-36.,-32.,-28.,-24.,-20.,-16.,-12.,-10.,-8.,-6.,-4.,-2.,0.,O,2.,4.,6.,8.,10.,12.,16.,20.,24.,28.,32.,40.,48.,56.,64.)
def table(file,rows):
    with open(file,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def values(folder,quick):
    plan=json.load(open(folder/'selection.json'))
    rows=list(csv.DictReader(open(folder/'calibration.csv')))
    with np.load(folder/'calibration.npz') as data:
        stats,steps,vals,seq=[data[k] for k in ('stats','steps','values','inputs')]
    length=10 if quick else 64
    sample=np.random.default_rng(873519).integers(0,128000,(1,length),dtype=np.int64)
    assert np.array_equal(sample,seq)
    assert list(steps)==([8,10,12] if quick else list(range(6,15)))
    assert tuple(vals)==((-24.,O,24.) if quick else LEVELS)
    assert stats.shape==(len(vals),len(steps),1,length-5,4) and np.isfinite(stats).all()
    assert np.abs(stats[list(vals).index(O),list(steps).index(10),...,3]).max()<2.e-5
    mean=stats.mean((2,3),dtype='d')
    for j,k in enumerate(steps):
        ix=min(range(len(vals)),key=lambda i:(mean[i,j,3],abs(vals[i]-O),vals[i])) if k!=10 else list(vals).index(O)
        assert plan[str(k)]==vals[ix]
        for i,v in enumerate(vals):
            q=rows[j*len(vals)+i]
            assert float(q['weight'])==v and int(q['best'])==int(ix==i)
            assert abs(float(q['kl'])-mean[i,j,3])<1.e-9
    return {int(a):b for a,b in plan.items()}
def audit(folder=Path('data/onecurve'),quick=False,B=50000):
    cfg=values(folder,quick)
    print('verified choices',cfg,flush=True)
    info=json.load(open(folder/'sources.json'))
    assert info==json.load(open('reports/native/knob-depth/new.json'))
    summaries=[];tests=[];optima=[];hits=[]
    for j,tag in enumerate(['news'] if quick else ['news','squad','tiny','test']):
        n=1 if quick else (4 if tag=='test' else 24)
        if not quick:
            rows=info[tag]['rows']
            ids={r['row'] for r in rows}
            assert len(ids)==n and not (ids&set(info['skip'].get(tag,[])))
            assert all(0<=r['start'] and r['total']>=128+r['start'] for r in rows)
        with np.load(folder/(tag+'.npz')) as data:
            stats,steps,vals=[data[s] for s in ('stats','steps','values')]
        assert list(steps)==list(cfg) and sorted(vals)==sorted(set(cfg.values())|{O,-24.,-19.375})
        assert stats.shape==(len(vals),len(steps),n,5 if quick else 123,4)
        assert np.isin(stats[...,:2],[0.,1.]).all() and np.min(stats[...,2:])>-2.e-5 and np.isfinite(stats).all()
        scores=stats.mean(3,dtype='d')*np.array([100.,100.,1.,1.])
        W=np.random.default_rng(319733+j).multinomial(n,[1/n]*n,B).astype('d')/n
        origin=list(vals).index(O)
        assert (scores[origin,list(steps).index(10),:,0]==100).all()
        assert np.abs(scores[origin,list(steps).index(10),:,3]).max()<2e-5
        K={}
        for i,w in enumerate(vals):
            base=dict(domain=tag,sequences=n,tokens=n*stats.shape[3],weight=w)
            for l,k in enumerate(steps):
                r=scores[i,l].mean(0)
                summaries.append(dict(**base,depth=k,chosen=int(cfg[k]==w),agree=r[0],accuracy=r[1],nll=r[2],kl=r[3],ppl=np.exp(r[2])))
            for z,name in enumerate(('agree','accuracy','nll','kl')):
                points=scores[i,:,:,z].T*(1 if z<2 else -1)
                opt=steps[points.mean(0).argmax()]
                optdraw=steps[(W@points).argmax(1)]
                optima.append(dict(**base,metric=name,best=opt,fraction=np.mean(optdraw==opt),
                       lo=np.quantile(optdraw,.025,method='inverted_cdf'),hi=np.quantile(optdraw,.975,method='inverted_cdf')))
                if z==3:K[float(w)]=int(opt)
        used=set(K[w] for w in set(cfg.values()) if w!=O)-{10}
        print('depth map',tag,K,flush=True)
        for k,w in cfg.items():
            if k==10:continue
            raw=scores[origin,list(steps).index(k)]
            got=scores[list(vals).index(w),list(steps).index(k)]
            diff=(got-raw)*[1.,1.,-1.,-1.]
            obs=W@diff
            mean=diff.mean(0)
            assert raw[:,3].min()>0
            frac=mean[3]/raw[:,3].mean()
            A=obs[:,3]/(W@raw[:,3]);q=np.quantile(A,[.025,.975])
            ok_dial=(K[w]-10)*(k-10)>0
            gate=(frac>=.5 and ok_dial and (k!=8 or min(mean[1:3])>0))
            hits.append(dict(domain=tag,weight=w,depth=k,kl_fraction=frac,low=q[0],high=q[1],nll_gain=mean[2],
                    acc_gain=mean[1],chosen_kl_opt=K[w],shifted=ok_dial,count_distinct=len(used),reaches=int(gate)))
            if k in [8,12]:print(tag,k,'fraction/acc/nll',np.round([frac,mean[1],mean[2]],6),flush=True)
            for z,name in enumerate(('agree','accuracy','nll','kl')):
                lo,hi=np.quantile(obs[:,z],[.025,.975])
                tests.append(dict(domain=tag,weight=w,depth=k,metric=name,gain=mean[z],lo=lo,hi=hi,
                    wins=(diff[:,z]>0).sum(),losses=(diff[:,z]<0).sum()))
    if quick:return
    for name,q in [('all',summaries),('optima',optima),('contrast',tests),('shift',hits)]:table('results/bd-'+name+'.csv',q)

def trace(folder=Path('reports/native/knob-depth')):
    rows=list(csv.DictReader(open(folder/'turns.csv')))
    with np.load(folder/'turns.npz') as data:
        assert len(rows)==len(LEVELS)*4 and tuple(data['levels'])==LEVELS
        x=data['source'];assert len(x)==len(set(x))==256
        cos,norm,g=[data[k] for k in ('cos','norm','g')]
        def first(x):
            return np.where(x.any(1),x.argmax(1)+4,-1)
        events=dict(angle45=first(cos<=np.sqrt(.5)),peak=cos.argmin(1)+4,quarter=first(norm[:,4:]<=norm[:,3:4]/4),
            gate=np.where(g[:,2]<=0,-2,first(g[:,3:]<=0)))
        I=np.flatnonzero((np.array(LEVELS)>=-24.)&(np.array(LEVELS)<=24.))
        results=[]
        for key,z in events.items():
            assert np.array_equal(data[key],z)
            r=[q for q in rows if q['event']==key]
            assert len(r)==len(z)
            for i,(v,row) in enumerate(zip(z,r)):
                assert float(row['weight'])==LEVELS[i] and int(row['observed'])==int((v>=0).sum())
                obs=v[v!=-2];m=np.quantile(np.where(obs<0,19,obs),.5,method='inverted_cdf') if len(obs) else 19
                assert (row['median']=='' and m==19) or int(row['median'])==m
            for i,j in zip(I,I[1:]):
                a,b=(r[k]['median'] for k in (i,j))
                both=(z[i]>=0)&(z[j]>=0)
                bad=int((z[i,both]>z[j,both]).sum())
                results.append(dict(event=key,left=LEVELS[i],right=LEVELS[j],median_a=a,median_b=b,
                     med_drop=int(int(a)>int(b)) if a and b else '',valid=int(both.sum()),back=bad,
                     same=int((z[i,both]==z[j,both]).sum()),later=int((z[i,both]<z[j,both]).sum())))
            print(key,'median reversals',sum(q['med_drop']==1 for q in results if q['event']==key))
    table('results/bd-monotone.csv',results)
    with np.load(folder/'splits.npz') as d:
        assert len(d['source'])==16 and not(set(x)&set(d['source']))
        rows=list(csv.DictReader(open(folder/'split-report.csv')))
        assert len(rows)==len(d['rel'])==36
        for r,v in zip(rows,d['rel']):
            assert np.isclose(float(r['relmean']),v.mean(),rtol=1.e-5) and np.isclose(float(r['relmax']),v.max())
        print('independent decomposition verified')
if __name__=='__main__':
    if 'smoke' in sys.argv:audit(Path('reports/native/curve-smoke'),True,100)
    elif 'trace' in sys.argv:trace()
    else:audit()
