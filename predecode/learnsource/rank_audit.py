"""Resample complete books, keeping observations paired across all three frozen networks."""
from rank_loss import *

def read_rank(part):
    runs=[]
    choices=[]
    for seed in SEEDS:
        with np.load(RANK/f'{part}-{seed}.npz') as f:runs.append({k:f[k] for k in f})
        choices.append(json.loads((RANK/f'selection-{seed}.json').read_text()))
    for r in runs[1:]:
        for key in ('doc','topic','models','present'):assert np.array_equal(r[key],runs[0][key])
    ids=runs[0]['models'].tolist()
    arrays={k:np.stack([v[k] for v in runs]).astype('float64') for k in ('hit','nll','alpha','chosen','bound')}
    assert arrays['bound'].max()<=math.log(2)+1.e-10
    assert np.isfinite(arrays['nll']).all() and (arrays['nll']>=0).all()
    if part=='independent':
        assert sha(RANK/'cases.csv')==json.loads((RANK/'material.json').read_text())['sha']
        with (RANK/'cases.csv').open() as f:index=list(csv.DictReader(f))
        for field,key in (('doc','doc'),('topic','book'),('present','correct_in_left')):
            assert np.array_equal(runs[0][field],[int(row[key]) for row in index])
    controls=choices[0]['eligible']
    assert all(v['eligible']==controls for v in choices)
    for i,plan in enumerate(choices):
        index=ids.index(plan['control'])
        for field,arr in arrays.items():
            assert np.array_equal(arr[i,index],arr[i,ids.index('selected-control')])
    best=[min(controls,key=lambda k:(-arrays['hit'][i,ids.index(k)].mean(),arrays['nll'][i,ids.index(k)].mean()))
          for i in range(len(runs))]
    for key,arr in arrays.items():
        selected=np.stack([arr[i,ids.index(k)] for i,k in enumerate(best)])
        arrays[key]=np.concatenate((arr,selected[:,None,:]),axis=1)
    ids.append('test-control')
    return ids,arrays,runs[0]['topic'],runs[0]['present'],best

def report_rank(part):
    ids,arrays,topics,present,best=read_rank(part)
    summary=[];grouped=[];pairs=[]
    labels,inv=np.unique(topics,return_inverse=True)
    total=np.bincount(inv)
    for idx,name in enumerate(ids):
        hit=arrays['hit'][:,idx]
        nll=arrays['nll'][:,idx]
        summary.append(dict(part=part,name=name,n=len(topics),titles=len(labels),covered=int(present.sum()),
            hit=hit.mean(),if_visible=hit[:,present].mean(),nll=nll.mean(),nll_visible=nll[:,present].mean(),
            alpha=arrays['alpha'][:,idx].mean(),chosen=arrays['chosen'][:,idx].mean(),
            control_names='|'.join(best) if name=='test-control' else '',
            **{f'hit_{s}':float(v.mean()) for s,v in zip(SEEDS,hit)},
            **{f'nll_{s}':float(v.mean()) for s,v in zip(SEEDS,nll)}))
        for j,k in enumerate(labels):
            mask=inv==j
            grouped.append(dict(part=part,name=name,topic=int(k),n=int(mask.sum()),visible=int(present[mask].sum()),
                               hit=hit[:,mask].mean(),nll=nll[:,mask].mean()))
        if name in ('forced','free','unforced','anchor','tuned-forced','tuned-free','selected-control','test-control'):
            print(part,name,'hit',round(hit.mean(),5),'NLL',round(nll.mean(),5),flush=True)
    if part=='develop':return summary,grouped,pairs
    rng=np.random.default_rng(88229)
    weights=rng.multinomial(len(total),np.full(len(total),1./len(total)),size=10000).astype(float)
    weights/=(weights@total)[:,None]
    comparisons={'forced':('free','unforced','forced/unforced','anchor','class'),
                 'forced-fixed':('free-fixed','class'),'forced/unforced':('free/unforced','free'),
                 'tuned-forced':('tuned-free','tuned-unforced','tuned-class','selected-control','test-control','anchor','flat'),
                 'tuned-forced-fixed':('tuned-free-fixed','tuned-class','selected-control','test-control')}
    for target,controls in comparisons.items():
        for control in controls:
            r=dict(part=part,target=target,control=control,groups=len(total))
            for key,arr in ((k,arrays[k]) for k in ('hit','nll')):
                dif=arr[:,ids.index(target)]-arr[:,ids.index(control)]
                sums=np.bincount(inv,weights=dif.mean(0))
                leave=(sums.sum()-sums)/(total.sum()-total)
                r[key+'_diff']=float(dif.mean())
                r[key+'_min_seed']=float(dif.mean(1).min())
                r[key+'_max_seed']=float(dif.mean(1).max())
                r[key+'_positive']=int((sums>0).sum())
                r[key+'_min_leave_one']=float(leave.min())
                r[key+'_max_leave_one']=float(leave.max())
                r[key+'_lo'],r[key+'_hi']=np.quantile(weights@sums,[.025,.975])
            if part=='independent' and (target,control) in (('forced','free'),('tuned-forced','selected-control')):
                threshold=.02 if target=='forced' else .01
                r['threshold']=threshold
                r['pass']=bool(r['hit_diff']>=threshold and r['hit_min_seed']>0 and
                    r['hit_positive']>len(total)/2 and r['hit_min_leave_one']>0 and
                    r['nll_diff']<=.02 and len(total)==8)
                print('primary',r,flush=True)
            pairs.append(r)
    return summary,grouped,pairs

def audit(external=True):
    summary=[];groups=[];pairs=[]
    for part in (SECTIONS if external else SECTIONS[:-1]):
        a,b,c=report_rank(part)
        summary.extend(a);groups.extend(b);pairs.extend(c)
    write_rows(RANK/'summary.csv',summary)
    write_rows(RANK/'by-title.csv',groups)
    write_rows(RANK/'paired.csv',pairs)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--partial',action='store_true')
    audit(not args.parse_args().partial)
