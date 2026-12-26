"""Cross-seed summaries and prespecified paired comparisons for the protected prefix study."""
from event_confirm import *
from audit import bootstrap
from collections import defaultdict

def fresh_table(part):
    records=[]
    for seed in SEEDS:
        file=REPLAY/f'source-{seed}'/f'{part}.npz'
        with np.load(file,allow_pickle=False) as f:
            records.append({k:f[k] for k in f})
    for k in ('models','doc','length'):
        assert all(np.array_equal(records[0][k],r[k]) for r in records[1:])
    assert len(set(records[0]['doc']))==len(records[0]['doc'])
    models=records[0]['models'].tolist()
    meta={k:np.stack([r[k] for r in records]) for k,v in records[0].items() if v.ndim==1 and k!='models'}
    out={}
    for i,name in enumerate(models):
        out[name]={k:np.stack([r[k][i] for r in records]).astype('float64')
                   for k,v in records[0].items() if v.ndim==2}
    return meta,out

def fresh_summary(part,meta,signals):
    table=[]
    for name,q in signals.items():
        limit=int(name[-3:])/1000
        row=dict(part=part,name=name,n=q['final'].shape[1],limit=limit,
               guarantee=not ('-free-' in name or name.startswith('single-gate')),
               worst_prefix=float(q['max_cost'].max()),
               violated=float((q['max_cost']>limit+1.e-8).mean()),
               baseline_accuracy=float(meta['base_acc'].mean()),baseline_nll=float(meta['base_nll'].mean()))
        if row['guarantee']:assert row['violated']==0,name
        for key in ('final','base','final_cost','path_cost','path_accuracy','worst','final_alpha',
                    'earned','event_total','events','before','affordable','winning','activated','eligible','ever'):
            if np.isfinite(q[key]).all():row[key]=float(q[key].mean())
        for key in ('repeat','novel'):
            den=int(meta[key].sum())
            row[key+'_count_per_seed']=den/len(SEEDS)
            if den:
                row[key+'_accuracy']=float(q[key+'_hit'].sum()/den)
                row[key+'_base']=float(meta['base_'+key].sum()/den)
        for j,s in enumerate(SEEDS):
            row['final_'+str(s)]=float(q['final'][j].mean())
            row['path_cost_'+str(s)]=float(q['path_cost'][j].mean())
        table.append(row)
    return table

def comparisons(meta,scores):
    primary=[('no-gain',.10),('plain',.10),('uniform-best',0.),('soft-tuned',0.),
             ('hard-tuned',0.),('hard-large',0.),('single-gate',0.),('random',.10)]
    main=scores['main-003']['final']
    diff=[main-scores[name+'-003']['final'] for name,_ in primary]
    assert np.all(meta['side']==meta['side'][0])
    draws=bootstrap(np.stack([v.mean(0) for v in diff],1),np.random.default_rng(90741),meta['side'][0])
    out=[]
    for j,(comp,cut) in enumerate(primary):
        lo,hi=np.quantile(draws[:,j],[.025,.975])
        sim=float(np.quantile(draws[:,j],.05/len(primary)))
        out.append(dict(reference=comp,delta=.003,n=main.shape[1],mean=float(diff[j].mean()),
            ci95_lo=lo,ci95_hi=hi,lower=sim,margin=cut,passed=bool(sim>cut),
            **{str(s):float(diff[j][i].mean()) for i,s in enumerate(SEEDS)}))
    return out

def audit_events():
    allrows=[];post=[]
    for part in STUDIES:
        meta,signals=fresh_table(part)
        rows=fresh_summary(part,meta,signals)
        allrows.extend(rows)
        if part=='fresh-alias':
            primary=comparisons(meta,signals)
            write_csv(REPLAY/'primary.csv',primary)
            for x in primary:print(x['reference'],round(x['mean'],6),round(x['lower'],6),x['passed'])
    write_csv(REPLAY/'summary.csv',allrows)
    for s in SEEDS:
        terms=json.loads((REPLAY/f'smoothing-{s}.json').read_text())['groups']
        for k,ids in terms.items():
            present=set(ids)
            post.append(dict(seed=s,cohort=k,n=len(ids),dev=len(present&set(POOL['dev'])),test=len(present&set(POOL['test']))))
    write_csv(REPLAY/'lexical-overlap.csv',post)
    for row in allrows:
        if row['name'].endswith('-003') and row['name'].rsplit('-',1)[0] in ('main','no-gain','hard-tuned',
            'uniform-best','soft-tuned','single-gate','ordinary-free','largeOrdinary-free','learned','large','short'):
            print(row['part'],row['name'],*[round(row.get(k,0.),6) for k in
                ('final','path_cost','path_accuracy','worst_prefix','violated','novel_accuracy','novel_base')])
if __name__=='__main__':audit_events()
