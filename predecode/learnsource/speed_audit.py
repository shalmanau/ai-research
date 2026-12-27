"""Reconcile per-window predictions for equal-corpus speed comparisons, using only NumPy."""
import argparse,csv,hashlib,json,os
from pathlib import Path
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
SPEED=HERE/'speed'
SEG=HERE/'segments'
SEEDS=(21713,5711,8849)
DELTA=.003
SPLITS=('book','random','window')
EVALUATE=('dev','books','wiki','stories')
TRANSFER=tuple('parallel-'+k for k in ('english','german','french','italian'))
NEW=('speed-prose','speed-wiki')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def writer(path,records):
    if not records:return
    with path.open('w') as f:
        columns=list(dict.fromkeys(k for row in records for k in row))
        out=csv.DictWriter(f,fieldnames=columns)
        out.writeheader();out.writerows(records)

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True)+'\n')

def text_topics(part,topics):
    if part!='wiki':return topics
    headings=json.loads((SEG/'material.json').read_text())['wiki_titles']
    if headings[27:30]==['Constant k filter','1 rad / s and a nominal impedance k','1 henry and capacitance C']:
        return np.where(np.isin(topics,[28,29]),27,topics)
    return topics

def loaded(part):
    records=[]
    for seed in SEEDS:
        path=SEG/f'{part}-{seed}.npz'
        info=SEG/(f'fit-time-{seed}.json' if part=='dev' else f'{part}-time-{seed}.json')
        assert sha(path)==json.loads(info.read_text())['sha']
        with np.load(path,allow_pickle=False) as a:
            records.append({k:a[k] for k in ('systems','topic','plain','safe')})
    for x in records[1:]:
        for key in ('systems','topic'):assert np.array_equal(x[key],records[0][key])
    return records[0],{key:np.stack([r[key] for r in records]) for key in ('plain','safe')}

MODES=('plain','safe')

def read(part):
    traces=[]
    for seed in SEEDS:
        path=SPEED/f'{part}-{seed}.npz'
        assert sha(path)==json.loads((SPEED/f'score-{part}-{seed}.json').read_text())['sha']
        with np.load(path) as a:traces.append({k:a[k] for k in a})
    for key in ('names','topic'):
        assert all(np.array_equal(a[key],traces[0][key]) for a in traces)
    names=traces[0]['names'].tolist()
    values={k:np.stack([v[k] for v in traces]) for k in (*MODES,'worst')}
    assert values['worst'].max()<=DELTA+1.e-9
    for mode in MODES:assert np.isfinite(values[mode]).all()
    return names,text_topics(part,traces[0]['topic']),values

def choices(names,values):
    groups={}
    for budget in ('fast','full','swap'):
        groups[budget]=[k for k in names if k.startswith(budget+'-')]
        groups[budget+'-other']=[k for k in groups[budget] if not k.startswith(budget+'-book-')]
        for split in SPLITS:
            tag=budget+'-'+split
            group=[k for k in groups[budget] if k.startswith(tag+'-')]
            groups[tag]=group
            groups[tag+'-adam']=[k for k in group if '-adam' in k]
    best={}
    for mode in MODES:
        means=values[mode].mean(-1)
        best[mode]={}
        for tag,group in groups.items():
            cols=[names.index(k) for k in group]
            best[mode][tag]=[group[i] for i in means[:,cols].argmin(-1)]
    return best

def add_calibrated_choices(out,names,values):
    """Supplementary only. The original 21-arm dev lock and decisions remain unchanged."""
    ids=[j for j,k in enumerate(names) if k.startswith(('full-','xc-'))]
    assert len(ids)==24
    for mode in MODES:
        selected=values[mode][:,ids].mean(-1).argmin(1)
        out[mode]['full+xc']=[names[ids[i]] for i in selected]

def lock():
    names,_,values=read('dev')
    out=choices(names,values)
    dest=SPEED/'selections.json'
    if dest.exists():assert out==json.loads(dest.read_text())
    write_json(dest,out)
    add_calibrated_choices(out,names,values)
    return out

def earlier(part,mode):
    if part in NEW:return None,None
    meta,values=loaded(part)
    labels=meta['systems'].tolist()
    return labels,values[mode]

def select(cube,names,keys):
    return np.stack([cube[j,names.index(k)] for j,k in enumerate(keys)])

def evaluate(part,choice):
    names,topics,values=read(part)
    best=choices(names,values)
    add_calibrated_choices(best,names,values)
    labels,inv=np.unique(topics,return_inverse=True)
    total=np.bincount(inv)
    table=[];titles=[];pairs=[]
    if part in ('speed-wiki','wiki','stories'):
        rng=np.random.default_rng(90743)
        weights=rng.multinomial(len(total),np.full(len(total),1./len(total)),size=10000).astype(float)
        weights/=(weights@total)[:,None]
    for mode in MODES:
        obs=values[mode]
        previous,original=earlier(part,mode)
        refs={**{k:[k]*3 for k in names if (k.endswith('-post') or k=='raw' or k.startswith(('xc-','oracle-')) or '-book-' in k)},
              **{'dev/'+k:v for k,v in choice[mode].items()},
              **{'test/'+k:v for k,v in best[mode].items()}}
        if previous is not None:
            refs['earlier/best']=[previous[j] for j in original.mean(-1).argmin(1)]
            for key in ('corpus-full-residual-hybrid','corpus-full-residual-dual','local-tiny-post-hybrid'):
                refs['earlier/'+key]=[key]*3
        for i,k in enumerate(names):
            val=obs[:,i]
            average=val.mean(0)
            table.append(dict(part=part,mode=mode,target=k,n=len(topics),nll=average.mean(),
                safe_max=values['worst'][:,i].max(),**dict(zip(map(str,SEEDS),val.mean(1)))))
            if part!='stories' and (k.endswith('-post') or k=='raw' or k.startswith(('xc-','oracle-')) or '-book-' in k):
                pooled=np.bincount(inv,weights=average)/total
                for title,size,mean in zip(labels,total,pooled):
                    titles.append(dict(part=part,mode=mode,target=k,topic=title,n=size,nll=mean))
            if k not in ('fast-book-post','full-book-post','swap-book-post','oracle-book','xc-book'):continue
            for ref,methods_ in refs.items():
                if ref==k:continue
                if ref.startswith('earlier/'):control=select(original,previous,methods_)
                else:control=select(obs,names,methods_)
                diff=control-val
                pooled=diff.mean(0)
                summed=np.bincount(inv,weights=pooled)
                rec=dict(part=part,mode=mode,target=k,ref=ref,models='|'.join(methods_),n=len(topics),
                     difference=pooled.mean(),within_001=int(diff.mean(1).min()>=-.01),
                     min_seed=diff.mean(1).min(),max_seed=diff.mean(1).max(),groups=len(labels),
                     wins=int((summed>0).sum()),minimum=(summed/total).min(),
                     min_leave_one_out=((summed.sum()-summed)/(total.sum()-total)).min(),
                     **dict(zip(map(str,SEEDS),diff.mean(1))))
                if part in ('speed-wiki','wiki','stories'):
                    rec['lo'],rec['hi']=np.quantile(weights@summed,[.025,.975])
                pairs.append(rec)
                if (mode=='plain' and ((k=='fast-book-post' and ref in ('full-book-post','test/full','swap-book-post')) or
                   (k=='full-book-post' and ref in ('full-window-post','full-random-post','test/full-other','full-book-no-history')))):
                    print(part,k,ref,'advantage',round(rec['difference'],5),'min',round(rec['min_seed'],5),
                         'wins',rec['wins'],flush=True)
    return table,titles,pairs

def single_seed_rows(part,seed):
    log=SPEED/f'score-{part}-{seed}.json'
    if not log.exists():return []
    archive=SPEED/f'{part}-{seed}.npz'
    assert sha(archive)==json.loads(log.read_text())['sha']
    with np.load(archive,allow_pickle=False) as pack:
        labels=pack['names'].tolist()
        groups,ix=np.unique(text_topics(part,pack['topic']),return_inverse=True)
        records=[]
        maximum=pack['worst'].max(1)
        assert maximum.max()<=DELTA+1.e-9
        for mode in MODES:
            data=pack[mode]
            options=[i for i,k in enumerate(labels) if k.startswith('full-')]
            best=options[int(np.argmin(data[options].mean(1)))]
            extended=options+[i for i,k in enumerate(labels) if k.startswith('xc-')]
            calibrated=extended[int(np.argmin(data[extended].mean(1)))]
            for j,label in enumerate(labels):
                row=dict(part=part,seed=seed,mode=mode,target=label,n=len(ix),
                         groups=len(groups),nll=data[j].mean(),best_full=labels[best],best_with_xc=labels[calibrated],
                         worst=float(maximum[j]))
                refs=('raw','full-book-post','full-window-post','full-random-post',
                     'xc-window','xc-random','oracle-book','oracle-window','oracle-random','best','best_with_xc')
                for ref in refs:
                    idx=best if ref=='best' else (calibrated if ref=='best_with_xc' else labels.index(ref))
                    gap=data[idx]-data[j]
                    row['gain_vs_'+ref]=gap.mean()
                    row['wins_vs_'+ref]=int((np.bincount(ix,weights=gap)>0.).sum())
                records.append(row)
    return records

def decisions(rows):
    criteria=[]
    for name,target,ref,operation,limit,stage in (
        ('adaptation','fast-book-post','full-book-post','min_seed',-.01,'original'),
        ('adaptation_best','fast-book-post','test/full','min_seed',-.01,'original'),
        ('source_window','full-book-post','full-window-post','difference',.01,'original'),
        ('source_random','full-book-post','full-random-post','difference',.01,'original'),
        ('adaptation_best_with_xc','fast-book-post','test/full+xc','min_seed',-.01,'supplementary')):
        matches=[r for r in rows if r['part'] in NEW and r['mode']=='plain' and r['target']==target and r['ref']==ref]
        observed={r['part']:float(r[operation]) for r in matches}
        result='incomplete' if set(observed)!=set(NEW) else ('pass' if min(observed.values())>=limit else 'fail')
        criteria.append(dict(criterion=name,stage=stage,target=target,ref=ref,mode='plain',statistic=operation,
                             lower_limit=limit,**{k:observed.get(k,'') for k in NEW},decision=result))
    return criteria

def audit():
    choice=lock()
    records=[];groups=[];diff=[]
    for part in EVALUATE+TRANSFER+NEW:
        if not all((SPEED/f'score-{part}-{seed}.json').exists() for seed in SEEDS):continue
        summary,bytitle,paired=evaluate(part,choice)
        records.extend(summary);groups.extend(bytitle);diff.extend(paired)
    writer(SPEED/'summary.csv',records)
    writer(SPEED/'by-title.csv',groups)
    writer(SPEED/'paired.csv',diff)
    writer(SPEED/'criteria.csv',decisions(diff))
    individuals=[]
    for part in NEW:
        for seed in SEEDS:individuals.extend(single_seed_rows(part,seed))
    writer(SPEED/'by-seed.csv',individuals)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--lock',action='store_true')
    if args.parse_args().lock:lock()
    else:audit()
