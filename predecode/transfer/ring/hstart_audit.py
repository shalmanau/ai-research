"""Reproduce the full-vocabulary comparisons. CIs use article-disjoint replicates only."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,sys
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/hstart')
OUT=Path('results/ring/hstart')
PILOT=Path('results/ring/vocabulary/validation-2-48')
FIELDS=('agree','accuracy','nll','kl')
D=(-1.,-1.,1.,1.)
S=(100.,100.,1.,1.)
PERIODS=((4,127),(0,127),(0,1),(1,4),(4,16),(16,32),(32,64),(64,96),(96,127))
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(v,p):
    with p.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=v[0].keys());wr.writeheader();wr.writerows(v)
def sign_p(x):
    y=x[x!=0];m=int((y>0).sum());n=len(y)
    return min(1.,2*sum(math.comb(n,i) for i in range(min(m,n-m)+1))/2**n)

def audit(load=True):
    meta=json.loads((ROOT/'manifest.json').read_text())
    assert meta['fields']==list(FIELDS) and meta['T']==128
    assert meta['model'][2]=='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
    checks={q.split()[1]:q.split()[4] for q in Path('results/ring/hstart_check.log').read_text().splitlines() if q.startswith('check ')}
    assert len(checks)==5
    assert all(meta['input'][k]['ids_sha']==v for k,v in checks.items())
    print('pilot replay',meta['pilot_sha'],meta['pilot_nll'])
    if (PILOT/'meta.json').exists():
        old=json.loads((PILOT/'meta.json').read_text())
        assert old['ids_sha']==meta['pilot_sha'] and old['docs']==meta['pilot_windows']
        with np.load(PILOT/'windows.npz') as z:
            score=z['native'][2,:,:,2].astype(float).mean()
            print('previous pilot',score,'delta',meta['pilot_nll']-score)
            assert abs(meta['pilot_nll']-score)<.005
    scores=read(ROOT/'scores.csv')
    data={}
    for phase in ('validation','test','news','test_extra','news_extra'):
        info=meta['input'][phase]
        n=info['windows']
        assert n==(6 if phase=='validation' else 48)
        labels=np.array(info['clusters']);oid=np.array(info['offsets'])
        assert labels.shape==(n,128)
        if phase.endswith('_extra'):
            earlier=phase.split('_')[0]
            seen=set(np.asarray(meta['input'][earlier]['clusters']).flatten().tolist())
            for mask in labels:
                ids=set(mask.tolist())
                assert not ids&seen
                assert len(ids)==1 or phase.startswith('news')
                seen|=ids
        else:assert np.array_equal(oid,np.arange(n)*128)
        print(phase,'clusters',len(np.unique(labels)), 'max first error',
              max(r['first_after'] for r in meta['diag'][phase]))
        assert all(np.isfinite([r['first_after'],r['first_before'],r['first_cast']]).all() for r in meta['diag'][phase])
        with np.load(ROOT/(phase+'.npz')) as file:arr={k:file[k].astype(float) for k in file.files}
        names={'10_native'}
        for k,methods in meta['plan'][phase].items():
            names.update(k+'_'+m for m in methods)
            assert {'native','hstart','temp',meta['best'][k]}<=set(methods)
        assert set(arr)==names
        for key,x in arr.items():
            assert x.shape==(n,127,4) and np.isfinite(x).all()
            assert np.isin(x[:,:,:2],(0.,1.)).all() and (x[:,:,2:]>=-1.e-4).all()
            if key=='10_native':
                assert (x[:,:,0]==1).all() and (x[:,:,3]==0).all()
        group=[q for q in scores if q['split']==phase]
        assert len(group)==len(arr)*3
        for q in group:
            y=arr[q['k']+'_'+q['method']][:,int(q['start']):int(q['end'])]
            assert int(q['positions'])==y.shape[0]*y.shape[1]
            assert np.allclose(y.mean((0,1))*S,[float(q[k]) for k in FIELDS],rtol=1.e-8)
            assert np.isclose(y[0,:,2].mean(),float(q['nll0']))
        data[phase]=arr
    for k in ('7','8','9'):
        val=data['validation']
        scores={name[len(k)+1:]:v[:,4:,2].mean() for name,v in val.items()
                if name.startswith(k+'_') and not name.endswith('_hstart')}
        assert meta['best'][k]==min(scores,key=scores.get)
        best=min(meta['grid'][k].values())
        assert abs(best-scores['temp'])<1.e-4
        print('D',k,'validation winner',meta['best'][k],'nll',round(min(scores.values()),5))
    return meta,data

def intervals(x,w):
    if w is None:return np.full((4,x.shape[1]),np.nan)
    return np.quantile(w@x,[.025,.975,.025/6,1-.025/6],axis=0)

def summarize(meta,data):
    rng=np.random.default_rng(535711)
    rows=[];effects=[];bydoc=[]
    for phase,arr in data.items():
        n=len(arr['10_native'])
        w=(rng.multinomial(n,np.full(n,1/n),size=20000)/n if phase.endswith('_extra') else None)
        for left,right in PERIODS:
            core={k:v[:,left:right].mean(1)*S for k,v in arr.items()}
            for name,x in core.items():
                k,method=name.split('_')
                row=dict(split=phase,start=left,end=right,k=k,method=method,windows=n)
                row.update(dict(zip(FIELDS,x.mean(0))));rows.append(row)
            for k in ('7','8','9'):
                key=k+'_hstart';value=core[key]
                refs=[k+'_native','10_native',k+'_'+meta['best'][k],k+'_temp']
                if k=='8' and left==4 and right==127:
                    refs.extend(name for name in core if name.startswith(k+'_') and name!=key)
                for ref in dict.fromkeys(refs):
                    base=core[ref];x=(base-value)*D
                    main=left==4 and right==127
                    bounds=intervals(x,w if main else None)
                    q=dict(split=phase,start=left,end=right,k=k,reference=ref,best=meta['best'][k],windows=n)
                    for j,name in enumerate(FIELDS):
                        q[name+'_gain']=x[:,j].mean()
                        for i,tag in enumerate(('lo','hi','lo6','hi6')):q[name+'_'+tag]=bounds[i,j]
                    kl=base[:,3].mean()
                    q['kl_reduction_pct']=100*x[:,3].mean()/kl if kl>1.e-6 else np.nan
                    q['nll_wins']=int((x[:,2]>0).sum())
                    q['nll_sign_p']=sign_p(x[:,2]) if main and w is not None else np.nan
                    q['kl_wins']=int((x[:,3]>0).sum())
                    q['kl_sign_p']=sign_p(x[:,3]) if main and w is not None else np.nan
                    effects.append(q)
                    if main and ref in [k+'_native',k+'_'+meta['best'][k],'10_native']:
                        print(phase,key,ref,'gain %.5f [%.5f %.5f]'%(q['nll_gain'],q['nll_lo'],q['nll_hi']),
                              'kl %.5f'%q['kl_gain'], 'wins',q['nll_wins'])
                        ids=np.asarray(meta['input'][phase]['clusters'])[:,5:]
                        per=(arr[ref][:,4:]-arr[key][:,4:])*S* np.asarray(D)
                        for doc in np.unique(ids):
                            mask=ids==doc
                            row=dict(split=phase,k=k,reference=ref,source=int(doc),positions=int(mask.sum()))
                            row.update(dict(zip(FIELDS,per[mask].mean(0))));bydoc.append(row)
    OUT.mkdir(exist_ok=True,parents=True)
    write(rows,OUT/'means.csv');write(effects,OUT/'effects.csv');write(bydoc,OUT/'doc.csv')
    print('verified',len(rows),'performance rows',len(effects),'effects',len(bydoc),'per-document records')
if __name__=='__main__':summarize(*audit())
