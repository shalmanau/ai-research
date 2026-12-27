"""Independent, NumPy-only reconciliation of reported means and stored per-example bounds.

Requires no raw text, checkpoint, project import, tokeniser, internet or GPU.
"""
from pathlib import Path
import csv,hashlib,json,math,os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import numpy as np
ROOT=Path(__file__).resolve().parent
SEEDS=(21713,5711,8849)

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def reconcile(directory,layout,archive_name,fields,*,split='part',key='name',file='summary.csv',special=''):
    path=ROOT/directory/file
    with path.open() as f:rows=list(csv.DictReader(f))
    seen=set()
    errors=[]
    bounds=0
    files={}
    for part in dict.fromkeys(r[split] for r in rows):
        labels=[]
        sources=[]
        for seed in SEEDS:
            source=path.parent/layout.format(part=part,seed=seed)
            files[str(source.relative_to(ROOT))]=sha(source)
            keys={col for col in fields.values()}|{archive_name,'doc','topic'}
            with np.load(source,allow_pickle=False) as archive:
                a={k:archive[k] for k in keys if k in archive}
            if sources:
                for k in ('doc','topic'):
                    if k in a:np.testing.assert_array_equal(a[k],sources[0][k])
            sources.append(a)
            labels.append(a[archive_name].tolist())
        assert len(set(labels[0]))==len(labels[0])
        assert all(sorted(v)==sorted(labels[0]) for v in labels)
        for row in rows:
            if row[split]!=part:continue
            label=row[key]
            mode=row.get('mode','')
            assert (part,label,mode) not in seen
            seen.add((part,label,mode))
            names=row.get('control_names','').split('|') if label=='test-control' else [label]*len(SEEDS)
            ids=[values.index(name) for values,name in zip(labels,names)]
            actual={}
            for output,field in fields.items():
                if output in ('safe','plain') and mode and output!=mode:continue
                column='nll' if output in ('safe','plain') and mode else output
                values=np.stack([a[field][i].astype(np.float64) for a,i in zip(sources,ids)])
                assert values.ndim==2 and values.shape[0]==3
                actual[field]=values
                if column not in row or not row[column]:continue
                value=values.max() if output in ('safe_max','max_budget','worst_prefix','maximum') else values.mean()
                err=abs(float(value)-float(row[column]))
                assert err<1.e-7,(source,label,output,field,value,row[column])
                errors.append(err)
            if special=='trie':
                assert (actual['delta']<=actual['bound']+1.e-10).all()
                assert actual['bound'].max()<=math.log(2)+1.e-10
                bounds+=actual['bound'].size
            elif special=='reserve' and row['guarantee']=='True':
                assert actual['max_cost'].max()<=float(row['limit'])+1.e-8
                bounds+=actual['max_cost'].size
            elif special=='prefix':
                k=fields['safe_max']
                assert actual[k].max()<=.003+1.e-9
                if mode!='plain':bounds+=actual[k].size
    print(str(path.relative_to(ROOT)),len(seen),'rows',len(errors),'means/extrema',bounds,'bounds',flush=True)
    return dict(rows=len(seen),reconciled=len(errors),max_error=max(errors),bound_checks=bounds,summary_sha=sha(path),files=files)

def audit():
    records={}
    common='source-{seed}/{part}.npz'
    simple='{part}-{seed}.npz'
    records['confirmation']=reconcile('confirmation',common,'models',
        dict(correct='correct',nll='nll'),split='split')
    records['reserve']=reconcile('reserve',common,'models',
        dict(final='final',path_cost='path_cost',worst_prefix='max_cost'),special='reserve')
    records['phrase']=reconcile('phrase',simple,'models',dict(hit='hit',query_delta='query_delta',base='base'))
    records['trie']=reconcile('trie',simple,'models',
        dict(hit='hit',nll='nll',delta='delta',max_budget='bound'),special='trie')
    if (ROOT/'trie/extra.csv').exists():
        records['extra']=reconcile('trie','extra-'+simple,'arms',dict(hit='hit',nll='nll',soft='soft'),file='extra.csv')
    if (ROOT/'trie/rank/summary.csv').exists():
        records['rank']=reconcile('trie/rank',simple,'models',dict(hit='hit',nll='nll',alpha='alpha'))
    records['segments']=reconcile('segments',simple,'systems',
        dict(plain='plain',safe='safe',safe_max='safe_max'),special='prefix')
    if (ROOT/'routing/summary.csv').exists():
        records['routing']=reconcile('routing',simple,'names',
            dict(plain='plain',safe='safe',safe_max='worst'),special='prefix',key='target')
    if (ROOT/'speed/summary.csv').exists():
        records['speed']=reconcile('speed',simple,'names',
            dict(plain='plain',safe='safe',safe_max='worst'),special='prefix',key='target')
    if (ROOT/'segments/parallel-summary.csv').exists():
        records['parallel']=reconcile('segments','parallel-'+simple,'systems',
            dict(plain='plain',safe='safe',safe_max='safe_max'),special='prefix',
            key='target',split='language',file='parallel-summary.csv')
    return records

if __name__=='__main__':
    records=audit()
    result=dict(records=records,reconciled=sum(r['reconciled'] for r in records.values()),
                bound_checks=sum(r['bound_checks'] for r in records.values()),
                maximum_error=max(r['max_error'] for r in records.values()))
    print('Reconciled',result['reconciled'],'fields and',result['bound_checks'],'bounds')
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
