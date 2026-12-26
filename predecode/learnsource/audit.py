"""Recompute all aggregates from paired predictions without opening the model or any texts."""
from common import *
import csv,math
from collections import defaultdict
ROOT=HERE/'confirmation'
def read(tag,root=ROOT,seeds=SEEDS):
    tables=[]
    for seed in seeds:
        with np.load(root/f'source-{seed}'/(tag+'.npz'),allow_pickle=False) as f:
            tables.append({k:f[k].copy() for k in f})
    a=tables[0]
    for v in tables[1:]:
        assert set(v)==set(a)
        for k in v:
            if v[k].ndim==1 and k!='donor_rate':assert np.array_equal(a[k],v[k]),(tag,k)
    assert len(set(a['doc']))==len(a['doc'])
    fixed={k:v for k,v in a.items() if v.ndim==1}
    if 'donor_rate' in fixed:fixed['donor_rate']=np.stack([v['donor_rate'] for v in tables])
    stacked={k:np.stack([v[k] for v in tables]).astype('float64') for k in a if a[k].ndim==2}
    assert (stacked['nll']>=-1e-8).all() and np.isfinite(stacked['nll']).all()
    if tag.startswith(('test-','many-')):
        key='alt' if tag.endswith('alias') else 'label'
        assert np.array_equal(stacked['pred']==a[key],stacked['correct'])
    return fixed,{str(m):{k:w[:,j] for k,w in stacked.items()} for j,m in enumerate(a['models'])}

def dump(path,table):
    keys=list(dict.fromkeys(k for r in table for k in r))
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(table)
def bootstrap(x,rng,strata=None,draws=30000):
    # Per-story mean over fixed seeds. Sampling frequencies are shared across comparisons.
    n=x.shape[0]
    if strata is None:strata=np.zeros(n)
    groups=[np.flatnonzero(strata==s) for s in np.unique(strata)]
    out=np.zeros((draws,x.shape[1]))
    for g in groups:
        p=np.full(len(g),1./len(g))
        for st in range(0,draws,512):
            k=min(512,draws-st)
            counts=rng.multinomial(len(g),p,size=k)
            out[st:st+k]+=counts@x[g]/n
    return out

def primary(tables,seeds):
    test,score=tables['test-alias']
    bg,guard=tables['guard']
    assert np.array_equal(score['raw']['pointer_pair'],score['shiftAtTest']['pointer_pair'])
    assert np.array_equal(score['center']['pointer_pair'],score['removeAtTest']['pointer_pair'])
    assert (guard['restricted']['broken']==0).all()
    assert (guard['restricted']['worst']<=-math.log(.15)+1e-6).all()
    assert (guard['restricted']['nll'].mean(1)-guard['base']['nll'].mean(1)<=-math.log(.15)*bg['donor_rate'].mean(1)+1e-6).all()
    for name in ('restricted','restrictedDirect','largeRestricted','restrictedWrong','addRule','constantRule'):
        assert (guard[name]['broken']==0).all()
    vals=[
        ('scalar_only_vs_raw',score['shiftAtTest']['correct']-score['raw']['correct'],.10),
        ('center_vs_raw',score['center']['correct']-score['raw']['correct'],.10),
        ('scalar_only_vs_random',score['shiftAtTest']['correct']-score['untrainedShift']['correct'],.10),
        ('restricted_exact',score['restricted']['correct'],.30),
        ('restricted_vs_global85',score['restricted']['correct']-score['global85']['correct'],-.02)]
    costs=[
        ('base_minus_scalar_nll',guard['base']['nll']-guard['shiftAtTest']['nll'],-.03),
        ('base_minus_restricted_nll',guard['base']['nll']-guard['restricted']['nll'],-.03),
        ('global85_minus_restricted_nll',guard['global85']['nll']-guard['restricted']['nll'],0.)]
    result=[]
    rng=np.random.default_rng(746317)
    for group,strata in ((vals,test['src']<test['dst']),(costs,None)):
        matrix=np.stack([r.mean(0) for _,r,_ in group],1)
        samples=bootstrap(matrix,rng,strata)
        for j,(tag,x,limit) in enumerate(group):
            lo,hi=np.quantile(samples[:,j],[.025,.975])
            lower=float(np.quantile(samples[:,j],.05/8))
            z=dict(metric=tag,threshold=limit,mean=float(x.mean()),ci95_lo=lo,ci95_hi=hi,
                   simultaneous_lower=lower,passed=bool(lower>limit),n=x.shape[1])
            z.update({str(seed):float(x[i].mean()) for i,seed in enumerate(seeds)})
            result.append(z)
    return result

def summarize(tag,meta,scores,seeds):
    rows=[]
    for name,r in scores.items():
        row={'split':tag,'name':name,'n':len(meta['doc'])}
        for k in ('correct','first','nll','pair','pointer_pair','extra_correct','gate','inside','outside','moved','broken','benefit'):
            if k in r:
                if k in ('pointer_pair','extra_correct') and r[k].min()<0:continue
                row[k]=float(r[k].mean())
        if 'worst' in r:
            row.update(max_cost=float(r['worst'].max()),false_name=float(r['false'].mean()/meta['notname'].mean()))
        if 'src' in meta:
            first=meta['src']<meta['dst']
            row.update(nonlast=float(r['correct'][:,first].mean()),last=float(r['correct'][:,~first].mean()))
        if 'book' in meta:
            row.update({f'book_{i}':float(r['correct'][:,meta['book']==i].mean()) for i in np.unique(meta['book'])})
            row['nll_token']=float(r['nll'].mean()/meta['tokens'].mean())
        for j,seed in enumerate(seeds):
            row['acc_'+str(seed)]=float(r['correct'][j].mean())
            row['nll_'+str(seed)]=float(r['nll'][j].mean())
        rows.append(row)
    return rows

def analyze(root=ROOT,seeds=SEEDS):
    names=['test-alias','test-clean','many-alias','many-clean','guard']
    tables={tag:read(tag,root,seeds) for tag in names}
    for p in sorted((root/f'source-{seeds[0]}').glob('cbt-*.npz')):
        if all((root/f'source-{seed}'/p.name).exists() for seed in seeds):
            tables[p.stem]=read(p.stem,root,seeds)
    rows=[]
    for tag,(meta,scores) in tables.items():
        rows.extend(summarize(tag,meta,scores,seeds))
    effects=primary(tables,seeds)
    dump(root/'summary.csv',rows)
    dump(root/'primary.csv',effects)
    a=tables['test-alias'][1]
    b=tables['test-clean'][1]
    paired=[]
    for name,r in a.items():
        q=b[name]
        paired.append(dict(name=name,joint=float((q['correct']*r['correct']).mean()),
             lost=float((q['correct']*(1-r['correct'])).mean()),gained=float(((1-q['correct'])*r['correct']).mean())))
    dump(root/'joint.csv',paired)
    comparisons=[]
    large=[k for k in a if k.startswith('large')]
    for challenger in ['response','small-target-cal','restricted','shiftAtTest','center']:
        for control in large:
            diff=a[challenger]['correct']-a[control]['correct']
            comparisons.append(dict(challenger=challenger,control=control,mean=diff.mean(),
                every_seed=bool((diff.mean(1)>0).all()),**{str(seed):diff[j].mean() for j,seed in enumerate(seeds)}))
    dump(root/'tenfold.csv',comparisons)
    print('eight predeclared tests')
    for r in effects:print(r['metric'],round(r['mean'],6),round(r['simultaneous_lower'],6),r['passed'])
    print('models',len(a),'splits',list(tables))
if __name__=='__main__':analyze()
