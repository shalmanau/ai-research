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

def compare_pairs(directory):
    """Check all paired means, seed extrema and grouped signs independently from saved predictions."""
    folder=ROOT/directory
    source=folder/'paired.csv'
    with source.open() as f:rows=list(csv.DictReader(f))
    maximum=0.
    count=0
    for part in dict.fromkeys(r['part'] for r in rows):
        per_seed=[]
        for seed in SEEDS:
            with np.load(folder/f'{part}-{seed}.npz',allow_pickle=False) as a:
                labels=a['names'].tolist()
                v={(mode,label):row for mode in ('plain','safe') for label,row in zip(labels,a[mode])}
                if per_seed:np.testing.assert_array_equal(a['topic'],topic)
                else:topic=a['topic']
            path=ROOT/'segments'/f'{part}-{seed}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as a:
                    np.testing.assert_array_equal(a['topic'],topic)
                    for mode in ('plain','safe'):
                        for label,row in zip(a['systems'].tolist(),a[mode]):
                            v[mode,'earlier/'+label]=row
            per_seed.append(v)
        if part=='wiki':topic=np.where((topic==28)|(topic==29),27,topic)
        _,ix=np.unique(topic,return_inverse=True)
        sizes=np.bincount(ix)
        for row in rows:
            if row['part']!=part:continue
            mode=row['mode'];target=row['target']
            keys=row['models'].split('|')
            if directory=='speed' and row['ref'].startswith('earlier/'):
                keys=['earlier/'+k for k in keys]
            assert len(keys)==len(SEEDS)
            difference=np.stack([a[mode,k]-a[mode,target] for a,k in zip(per_seed,keys)])
            grouped=np.bincount(ix,weights=difference.mean(0))
            per_seed_means=difference.mean(1)
            checks=dict(difference=difference.mean(),min_seed=per_seed_means.min(),max_seed=per_seed_means.max(),
                  groups=len(sizes),wins=(grouped>0.).sum(),minimum=(grouped/sizes).min(),
                  min_leave_one_out=((grouped.sum()-grouped)/(sizes.sum()-sizes)).min())
            if directory=='speed':checks['within_001']=int(per_seed_means.min()>=-.01)
            for name,value in checks.items():
                err=abs(float(row[name])-float(value))
                maximum=max(maximum,err)
                assert err<1.e-10,(source,part,mode,target,row['ref'],name,value,row[name])
                count+=1
    print(str(source.relative_to(ROOT)),len(rows),'paired rows',count,'paired summaries',flush=True)
    return dict(rows=len(rows),reconciled=count,max_error=maximum,summary_sha=sha(source),bound_checks=0)

def independent_books():
    """Include partially completed three-start panels without extrapolating their means."""
    root=ROOT/'speed'
    path=root/'by-seed.csv'
    with path.open() as f:rows=list(csv.DictReader(f))
    count=0;worst=0.;files={}
    for part,seed in sorted({(r['part'],r['seed']) for r in rows}):
        source=root/f'{part}-{seed}.npz'
        digest=sha(source)
        assert digest==json.loads((root/f'score-{part}-{seed}.json').read_text())['sha']
        files[str(source.relative_to(ROOT))]=digest
        with np.load(source,allow_pickle=False) as a:
            names=a['names'].tolist()
            arrays={key:a[key] for key in ('plain','safe','worst')}
            assert arrays['worst'].max()<=.003+1.e-9
            groups,ix=np.unique(a['topic'],return_inverse=True)
        full=[n for n in names if n.startswith('full-')]
        extended=full+[n for n in names if n.startswith('xc-')]
        assert len(full)==21 and len(extended)==24
        for row in rows:
            if row['part']!=part or row['seed']!=seed:continue
            data=arrays[row['mode']]
            j=names.index(row['target'])
            value=data[j]
            assert int(row['n'])==len(value) and len(groups)==int(row['groups'])
            best=min(full,key=lambda key:float(data[names.index(key)].mean()))
            calibrated=min(extended,key=lambda key:float(data[names.index(key)].mean()))
            assert row['best_full']==best
            assert row['best_with_xc']==calibrated
            checks=dict(nll=value.mean(),worst=arrays['worst'][j].max())
            for tag in row:
                if not tag.startswith('gain_vs_'):continue
                ref=tag[len('gain_vs_'):]
                chosen={'best':best,'best_with_xc':calibrated}.get(ref,ref)
                d=data[names.index(chosen)]-value
                checks[tag]=d.mean()
                checks['wins_vs_'+ref]=(np.bincount(ix,weights=d)>0).sum()
            for tag,amount in checks.items():
                delta=abs(float(row[tag])-float(amount))
                assert delta<1.e-10,(source,tag,amount,row[tag])
                worst=max(worst,delta);count+=1
    print('speed/by-seed.csv',len(rows),'rows',count,'independent fields',flush=True)
    return dict(rows=len(rows),reconciled=count,max_error=worst,bound_checks=0,files=files,summary_sha=sha(path))

def criteria():
    """Reconstruct thresholds from raw NLL arrays, without reading the paired-effects table."""
    root=ROOT/'speed';path=root/'criteria.csv'
    with path.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==5
    expected={}
    for part in ('speed-prose','speed-wiki'):
        files=[root/f'{part}-{seed}.npz' for seed in SEEDS]
        if not all(p.is_file() for p in files):continue
        scores=[]
        for file in files:
            with np.load(file,allow_pickle=False) as pack:
                scores.append(dict(zip(pack['names'].tolist(),pack['plain'].mean(-1))))
        observed={key:np.asarray([r[key] for r in scores]) for key in scores[0]}
        fast=observed['fast-book-post'];full=observed['full-book-post']
        original=np.stack([v for k,v in observed.items() if k.startswith('full-')]).min(0)
        plus=np.stack([v for k,v in observed.items() if k.startswith(('full-','xc-'))]).min(0)
        expected[part]=dict(adaptation=(full-fast).min(),adaptation_best=(original-fast).min(),
            source_window=(observed['full-window-post']-full).mean(),
            source_random=(observed['full-random-post']-full).mean(),
            adaptation_best_with_xc=(plus-fast).min())
    errors=[]
    for row in rows:
        key=row['criterion']
        limit=-.01 if key.startswith('adaptation') else .01
        assert float(row['lower_limit'])==limit
        values=[]
        for part in ('speed-prose','speed-wiki'):
            if part not in expected:
                assert not row[part];continue
            actual=expected[part][key]
            values.append(actual)
            errors.append(abs(actual-float(row[part])))
        conclusion='incomplete' if len(values)<2 else ('pass' if min(values)>=limit else 'fail')
        assert conclusion==row['decision']
    assert max(errors,default=0.)<1.e-10
    print('speed/criteria.csv',len(rows),'verified threshold decisions',flush=True)
    return dict(rows=len(rows),reconciled=len(errors)+2*len(rows),max_error=max(errors,default=0.),
                bound_checks=0,summary_sha=sha(path))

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
    for folder in ('routing','speed'):
        if (ROOT/folder/'paired.csv').exists():
            records[folder+'-pairs']=compare_pairs(folder)
    if (ROOT/'speed/by-seed.csv').exists():records['individuals']=independent_books()
    if (ROOT/'speed/criteria.csv').exists():records['decisions']=criteria()
    return records

if __name__=='__main__':
    records=audit()
    result=dict(records=records,reconciled=sum(r['reconciled'] for r in records.values()),
                bound_checks=sum(r['bound_checks'] for r in records.values()),
                maximum_error=max(r['max_error'] for r in records.values()))
    print('Reconciled',result['reconciled'],'fields and',result['bound_checks'],'bounds')
    (ROOT/'verification.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
