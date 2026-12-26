"""Recalculate the per-window phase-offset diagnostics and paired intervals."""
import os
for k in 'OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS'.split():os.environ[k]='1'
from pathlib import Path
import numpy as np
import csv,json,sys
OUT=Path('results/ring')
SOURCE=Path(sys.argv[1]) if len(sys.argv)>1 else OUT/'offset'
SEEDS=(173,821,1901)
MODES=('tied','multidepth')
SMOKE='--smoke' in sys.argv
if SMOKE:SEEDS=(173,);OUT=SOURCE
FIELDS=('acc','bpb')
def write(data,name):
    with (OUT/name).open('w') as f:
        writer=csv.DictWriter(f, fieldnames=data[0].keys());writer.writeheader();writer.writerows(data)

def retrieve():
    observed={};geometry=[];metadata={};standalone=reference=0.
    for mode in MODES:
        layers=[3,4,5,7,8] if mode=='tied' else [4,8]
        for s in SEEDS:
            file=SOURCE/f'offset-{mode}-s{s}.json'
            desc=json.loads(file.read_text())
            assert desc['smoke']==SMOKE and desc['mode']==mode and desc['seed']==s
            assert tuple(desc['fields'])==FIELDS and set(desc['depths'])==set(layers+[6])
            assert desc['reference_error']<1e-4 and desc['worst']<1e-4
            assert desc['dev_n']==(4096 if SMOKE else 81920)
            standalone=max(standalone,desc['worst']);reference=max(reference,desc['reference_error'])
            for k in ('dev_sha','evalsha'):
                if k in metadata:assert metadata[k]==desc[k]
                metadata[k]=desc[k]
            with np.load(file.with_suffix('.npz')) as filedata:z=dict(filedata)
            for d in layers:
                relations=desc['relations'][str(d)]
                b=z[f'bias{d}_mean'].astype(float)
                assert b.shape==(64,) and np.linalg.norm(b)>0
                for name,row in relations.items():
                    val=z[f'bias{d}_{name}'].astype(float)
                    n=np.linalg.norm(val)
                    ratio=np.linalg.norm(val-b)/np.linalg.norm(b)
                    cos=val@b/(np.linalg.norm(b)*n) if n>0 else 0.
                    assert np.allclose([n,ratio,cos],[row['norm'],row['discrepancy'],row['cosine']],atol=2e-6)
                    if name in ('shuffle','random','reverse'):assert np.isclose(n,np.linalg.norm(b))
                    geometry.append(dict(mode=mode,seed=s,depth=d,estimator=name,norm=n,relative_error=ratio,cosine=cos))
                for split in ('pg','wiki'):
                    docs=z[split+'_docs']
                    groups,counts=np.unique(docs,return_counts=True)
                    if split in metadata:assert np.array_equal(metadata[split],docs)
                    metadata[split]=docs
                    if not SMOKE:
                        assert len(groups)==(20 if split=='pg' else 320) and len(set(counts))==1 and len(docs)==320
                    keys={name[len(f'{split}_d{d}_'):]:arr for name,arr in z.items() if name.startswith(f'{split}_d{d}_')}
                    extra={'residual_only','nonlinear_only','remove_from_teacher'} if mode=='tied' and d in (4,8) else set()
                    assert set(keys)==set(relations)|extra|{'err'}
                    keys['teacher']=z[split+'_teacher']
                    for name,arr in keys.items():
                        assert np.isfinite(arr).all() and arr.shape==(len(docs),4 if name=='err' else 2)
                        if name!='err':
                            assert (arr>=0.).all() and (arr[:,0]<=1).all()
                            assert np.array_equal(arr[:,0]*256,np.rint(arr[:,0]*256))
                        a=np.stack([arr[docs==j].astype(float).mean(0) for j in groups])
                        if name!='err':a[:,0]*=100
                        observed.setdefault((mode,d,split),{}).setdefault(name,[]).append(a)
    for tables in observed.values():
        for name,rows in tables.items():
            assert len(rows)==len(SEEDS)
            tables[name]=np.stack(rows)
    print('verified',sum(len(t) for t in observed.values())*len(SEEDS),'measurements',
          'max stand-alone discrepancy',standalone,'max previous window difference',reference)
    write(geometry,'offset_geometry.csv')
    return observed

def effects(observed):
    means=[];error_rows=[];contrasts=[]
    rng=np.random.default_rng(8156)
    for (mode,depth,split),methods in sorted(observed.items()):
        meta=dict(mode=mode,depth=depth,split=split)
        err=methods.pop('err')
        n=err.shape[1]
        w=rng.multinomial(n,np.full(n,1/n),size=200 if SMOKE else 10000)/n
        for label,metric in (('raw',err[:,:,:2]),('centered',err[:,:,2:])):
            selected=w@metric.mean(0)
            draw_share=1-selected[:,1]/selected[:,0]
            elo,ehi=np.percentile(draw_share,[2.5,97.5])
            total,corrected=metric.mean((0,1))
            error_rows.append(dict(**meta,metric=label,total=total,corrected=corrected,share=1-corrected/total,lo=elo,hi=ehi))
        rows=[]
        for name,x in methods.items():
            rec=dict(**meta,method=name,acc=x[:,:,0].mean(),bpb=x[:,:,1].mean())
            for s,v in zip(SEEDS,x[:,:,0].mean(1)):rec[f'acc_{s}']=v
            means.append(rec)
            if name!='raw':rows.append((name+'_minus_raw',x-methods['raw']))
            if name not in ('raw','mean'):rows.append((name+'_minus_mean',x-methods['mean']))
            if name=='mean':rows.append(('mean_minus_teacher',x-methods['teacher']))
        if 'residual_only' in methods:
            a=methods['residual_only'];c=methods['nonlinear_only'];q=methods['mean'];u=methods['raw']
            rows.extend([('interaction',q+u-a-c),('residual_average',(a-u+q-c)/2),
                         ('nonlinear_average',(c-u+q-a)/2),
                         ('remove_minus_teacher',methods['remove_from_teacher']-methods['teacher'])])
        block=np.concatenate([x.mean(0) for name,x in rows],1)
        draws=(w@block).reshape(len(w),len(rows),2)
        lo,hi=np.percentile(draws,[2.5,97.5],axis=0)
        for j,(name,x) in enumerate(rows):
            row=dict(**meta,effect=name,groups=n)
            for i,k in enumerate(FIELDS):
                row[k]=x[:,:,i].mean();row[k+'_lo']=lo[j,i];row[k+'_hi']=hi[j,i]
                for s,v in zip(SEEDS,x[:,:,i].mean(1)):row[f'{k}_{s}']=v
            contrasts.append(row)
            if name in ('mean_minus_raw','mean_minus_teacher','const_ascii_minus_mean','iid_ascii_minus_mean',
                        'interaction','residual_average','nonlinear_average','remove_minus_teacher'):
                print(mode,depth,split,name,*(round(row[k],3) for k in ('acc','acc_lo','acc_hi','bpb')))
    write(means,'offset_means.csv');write(contrasts,'offset_effects.csv');write(error_rows,'offset_errors.csv')

if __name__=='__main__':effects(retrieve())
