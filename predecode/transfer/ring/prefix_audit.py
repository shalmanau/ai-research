"""Re-estimate fixed-prefix and all-query late-entry effects from saved token metrics."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,math,json,sys
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../data/prefix')
HSTART=Path(sys.argv[2]) if len(sys.argv)>2 else Path('../data/hstart')
OUT=Path('results/ring/prefix')
FIELDS=('agree','accuracy','nll','kl')
PERIODS=((32,127),(32,64),(64,96),(96,127),(126,127))
K=(7,8,9)
PS=(1,2,4,8,16,32)
S=np.array([100.,100.,1.,1.])
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(v,p):
    with p.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=v[0].keys());wr.writeheader();wr.writerows(v)
def sign_p(x):
    y=x[x!=0];m=int((y>0).sum());n=len(y)
    return min(1.,2*sum(math.comb(n,i) for i in range(min(m,n-m)+1))/2**n)

def audit():
    OUT.mkdir(exist_ok=True,parents=True)
    meta=json.loads((ROOT/'manifest.json').read_text())
    assert meta['fields']==list(FIELDS) and meta['T']==128
    assert meta['model'][2]=='17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0'
    checks={q.split()[1]:q.split()[4] for q in Path('results/ring/hstart_check.log').read_text().splitlines() if q.startswith('check ')}
    assert len(checks)==5
    control=(json.loads((HSTART/'manifest.json').read_text()) if (HSTART/'manifest.json').exists() else None)
    if control:
        assert all(control[k]==meta[k] for k in ('fields','T','model','tokenizer_sha','config_sha','corpora'))
    scores=read(ROOT/'scores.csv');data={};errors=[];replay=[]
    tags={'10_teacher'}|{f'{k}_{mode}' for k in K for mode in ('p0','p1','p2','p4','p8','p16','p32','rest','late')}
    for phase in ('validation','test_extra','news_extra'):
        info=meta['input'][phase]
        n=info['windows']
        assert info['ids_sha']==checks[phase]
        if control:assert info==control['input'][phase]
        assert n==(6 if phase=='validation' else 48)
        labels=np.array(info['clusters']);oid=np.array(info['offsets'])
        assert labels.shape==(n,128)
        if phase.endswith('_extra'):
            seen=set()
            for mask in labels:
                ids=set(mask.tolist())
                assert not ids&seen
                assert len(ids)==1 or phase.startswith('news')
                seen|=ids
        else:assert np.array_equal(oid,np.arange(n)*128)
        rows=meta['diag'][phase]
        for k in K:
            selected=[q for q in rows if q['k']==k]
            assert sum(q['n'] for q in selected)==n
            names=set().union(*(set(q) for q in selected))-{'k','start','n'}
            for field in sorted(names):
                seq=[q[field] for q in selected if field in q]
                assert np.isfinite(seq).all() and min(seq)>=0
                errors.append(dict(split=phase,k=k,metric=field,n=len(seq),max=max(seq)))
                if field!='kv0_self' and max(seq)>.005:print('review relative difference',phase,k,field,max(seq))
        with np.load(ROOT/(phase+'.npz')) as file:arr={k:file[k].astype(float) for k in file.files}
        assert set(arr)==tags
        for key,x in arr.items():
            assert x.shape==(n,127,4) and np.isfinite(x).all()
            assert np.isin(x[:,:,:2],(0.,1.)).all() and (x[:,:,2:]>=-1.e-4).all()
            if key=='10_teacher':
                assert (x[:,:,0]==1).all() and (x[:,:,3]==0).all()
            if '_p' in key and not key.endswith('_p0'):
                p=int(key.split('_p')[1])
                assert abs(x[:,:p,3]).max()<1.e-4
        group=[q for q in scores if q['split']==phase]
        assert len(group)==len(arr)*5
        for q in group:
            y=arr[q['k']+'_'+q['method']][:,int(q['start']):int(q['end'])]
            assert int(q['positions'])==y.shape[0]*y.shape[1]
            assert np.allclose(y.mean((0,1))*S,[float(q[k]) for k in FIELDS],rtol=1.e-8)
        if control:
            with np.load(HSTART/(phase+'.npz')) as raw:
                for k,mode,alt in [(k,'p0','native') for k in K]+[(k,'p1','hstart') for k in K]+[(10,'teacher','native')]:
                    x=arr[f'{k}_{mode}'][:,32:,:]
                    y=raw[f'{k}_{alt}'][:,32:,:].astype(float)
                    z=np.abs(x-y)
                    replay.append(dict(split=phase,k=k,method=mode,top1_delta_sum=z[:,:,1].sum(),
                                       agree_delta_sum=z[:,:,0].sum(),nll_max=z[:,:,2].max(),kl_max=z[:,:,3].max(),
                                       nll_mean=z[:,:,2].mean(),kl_mean=z[:,:,3].mean()))
        data[phase]=arr
    write(errors,OUT/'numeric.csv')
    if control:write(replay,OUT/'replay.csv')
    print('max errors',[(k,max(q['max'] for q in errors if q['metric']==k)) for k in sorted(names)])
    return data

def summarize(data):
    rng=np.random.default_rng(108604)
    rows=[];effects=[]
    for phase,arr in data.items():
        n=len(arr['10_teacher'])
        w=(rng.multinomial(n,np.full(n,1/n),size=20000)/n if phase.endswith('_extra') else None)
        for left,right in PERIODS:
            core={k:v[:,left:right].mean(1)*S for k,v in arr.items()}
            for name,x in core.items():
                k,method=name.split('_')
                row=dict(split=phase,start=left,end=right,k=k,method=method,windows=n)
                row.update(dict(zip(FIELDS,x.mean(0))));rows.append(row)
            for k in K:
                L={name.split('_')[1]:v for name,v in core.items() if name.startswith(str(k)+'_')}
                L['teacher']=core['10_teacher']
                for j,metric in enumerate(FIELDS):
                    x={name:v[:,j]*(1 if j>=2 else -1) for name,v in L.items()}
                    G={name:x['p0']-y for name,y in x.items()}
                    values={'single':G['p1'],'full':G['late'],'rest':G['rest'],'missing':x['p1']-x['late'],
                            'direct':x['rest']-x['late'],'interaction':G['late']-G['p1']-G['rest'],
                            'margin90':G['p1']-.9*G['late'],'teacher_gap':x['p1']-x['teacher']}
                    for p in PS[1:]:values[f'p{p}_over_p1']=x['p1']-x[f'p{p}']
                    mat=np.stack(list(values.values()),axis=1)
                    if w is not None:
                        bounds=np.quantile(w@mat,[.025,.975,.025/12,1-.025/12],axis=0)
                    else:bounds=np.full((4,mat.shape[1]),np.nan)
                    for i,(tag,y) in enumerate(values.items()):
                        full=G['late'].mean()
                        ratio=G['p1'].mean()/full if j>=2 and full>.05 else np.nan
                        row=dict(split=phase,k=k,start=left,end=right,metric=metric,contrast=tag,mean=y.mean(),
                                 lo=bounds[0,i],hi=bounds[1,i],lo12=bounds[2,i],hi12=bounds[3,i],
                                 positive=int((y>0).sum()),windows=n,sign_p=sign_p(y) if w is not None else np.nan,
                                 recovery=ratio)
                        effects.append(row)
                    if left==32 and right==127 and j>=2:
                        print(phase,k,metric,' '.join(f'{name} {x[name].mean():.5f}' for name in ('p0','p1','rest','late')),
                              'recovery %.4f'%ratio,'margin lower %.6f'%bounds[2,6])
    write(rows,OUT/'means.csv');write(effects,OUT/'effects.csv')
    print('verified',len(rows),'performance rows',len(effects),'effects')
if __name__=='__main__':summarize(audit())
