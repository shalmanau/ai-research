"""Recompute paired effects and text-level intervals using archived predictions only."""
from route_fit import *
from segment_audit import loaded as segments,text_topics

def read(part):
    traces=[]
    for seed in SEEDS:
        path=ROUTE/f'{part}-{seed}.npz'
        assert sha(path)==json.loads((ROUTE/f'score-{part}-{seed}.json').read_text())['sha']
        with np.load(path) as a:traces.append({k:a[k] for k in a})
    for key in ('names','topic'):
        assert all(np.array_equal(a[key],traces[0][key]) for a in traces)
    meta,baseline=segments(part)
    assert np.array_equal(meta['topic'],traces[0]['topic'])
    count=len(traces[0]['names'])
    names=traces[0]['names'].tolist()+['earlier/'+v for v in meta['systems'].tolist()]
    vals={k:np.stack([v[k] for v in traces]) for k in ('plain','safe','worst','mixture')}
    assert vals['worst'].max()<=DELTA+1.e-9
    for mode in ('plain','safe'):
        vals[mode]=np.concatenate((vals[mode],baseline[mode]),1)
        assert np.isfinite(vals[mode]).all()
    return names,count,text_topics(part,meta['topic']),vals

def best(names,means):
    subsets={}
    for budget in ('tiny','full'):
        for split in SPLITS:
            tag=budget+'-'+split+'-'
            subsets[tag+'adam']=[i for i,k in enumerate(names) if k.startswith(tag+'adam')]
        subsets[budget+'-other']=[i for i,k in enumerate(names) if k.startswith((budget+'-window-',budget+'-random-'))]
        subsets[budget+'-any']=[i for i,k in enumerate(names) if k.startswith(budget+'-')]
    subsets['earlier']=[i for i,k in enumerate(names) if k.startswith('earlier/')]
    subsets['earlier-tiny']=[i for i,k in enumerate(names) if k.startswith('earlier/') and
           not any(term in k for term in ('counts-','corpus-','replay-','full-','unigram-1280'))]
    subsets['full-combined']=subsets['earlier']+subsets['full-any']
    return {key:[names[ids[i]] for i in means[:,ids].argmin(1)] for key,ids in subsets.items()}

def lock():
    names,count,topics,values=read('dev')
    choice={mode:best(names,values[mode].mean(-1)) for mode in ('plain','safe')}
    dest=ROUTE/'selections.json'
    if dest.exists():assert choice==json.loads(dest.read_text())
    write_json(dest,choice)
    return choice

def aggregate(part,choice):
    names,count,topics,values=read(part)
    table=[];bytopic=[];paired=[]
    groups,inv=np.unique(topics,return_inverse=True)
    total=np.bincount(inv)
    with np.load(SEG/'overlap.npz') as prev:
        unique=prev[f'{part}_old_24']==0
        unique&=prev[f'{part}_train_24']==0
    if part in ('wiki','stories'):
        rng=np.random.default_rng(74471)
        weights=rng.multinomial(len(total),np.full(len(total),1./len(total)),size=10000).astype(float)
        weights/=(weights@total)[:,None]
    for mode in ('plain','safe'):
        data=values[mode]
        best_test=best(names,data.mean(-1))
        labels={f'dev/{k}':v for k,v in choice[mode].items()}
        labels.update({f'test/{k}':v for k,v in best_test.items()})
        for i,k in enumerate(names[:count]):
            target=data[:,i]
            average=target.mean(0)
            proportions=values['mixture'][:,i].astype(float).mean((0,1))
            table.append(dict(part=part,mode=mode,target=k,n=len(topics),nll=average.mean(),n_unique=unique.sum(),
                     nll_unique=average[unique].mean(),safe_max=values['worst'][:,i].max(),
                     **{str(s):x for s,x in zip(SEEDS,target.mean(1))},**dict(zip(INPUTS,proportions))))
            if part!='stories':
                for topic in groups:
                    ok=topics==topic
                    bytopic.append(dict(part=part,mode=mode,target=k,topic=int(topic),n=ok.sum(),nll=average[ok].mean()))
            if part=='dev' or k not in ('tiny-book-post','full-book-post','tiny-window-post','full-window-post'):continue
            budget=k.split('-')[0]
            direct={tag:[tag]*len(SEEDS) for tag in names[:count] if tag!=k and
                    (tag.endswith('-post') or tag.startswith(budget+'-'))}
            for alt in ('local-fixed','corpus-fixed','local-tiny-post-hybrid','local-full-post-hybrid',
                        'corpus-full-post-hybrid','corpus-full-residual-dual','corpus-full-residual-hybrid'):
                direct['earlier/'+alt]=['earlier/'+alt]*len(SEEDS)
            recent={**direct,**labels}
            for ref,methods in recent.items():
                diff=np.stack([data[j,names.index(m)] for j,m in enumerate(methods)])-target
                pooled=diff.mean(0)
                summed=np.bincount(inv,weights=pooled)
                rec=dict(part=part,mode=mode,target=k,ref=ref,models='|'.join(methods),
                    difference=pooled.mean(),unique_difference=pooled[unique].mean(),
                    min_seed=diff.mean(1).min(),max_seed=diff.mean(1).max(),groups=len(groups),
                    wins=int((summed>0).sum()),minimum=(summed/total).min(),
                    min_leave_one_out=((summed.sum()-summed)/(total.sum()-total)).min())
                if part in ('wiki','stories'):rec['lo'],rec['hi']=np.quantile(weights@summed,[.025,.975])
                paired.append(rec)
                if ref in ('full-window-post','full-random-post','test/full-combined','test/earlier','test/earlier-tiny') and k.endswith('book-post'):
                    print(part,mode,k,ref,'difference',round(rec['difference'],5),'wins',rec['wins'],flush=True)
    return table,bytopic,paired

def audit():
    choice=lock()
    records=[];groups=[];diff=[]
    for part in EVAL:
        summary,bytitle,paired=aggregate(part,choice)
        records.extend(summary);groups.extend(bytitle);diff.extend(paired)
    writer(ROUTE/'summary.csv',records)
    writer(ROUTE/'by-title.csv',groups)
    writer(ROUTE/'paired.csv',diff)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--lock',action='store_true')
    if args.parse_args().lock:lock()
    else:audit()
