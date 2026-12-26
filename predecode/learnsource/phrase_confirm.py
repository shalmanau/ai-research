"""Fixed decisions from a distinct CBT validation sample, evaluated on human books and articles."""
from phrase_eval import *

def selections():
    with open(PHRASE/'pilot.csv') as f:raw=list(csv.DictReader(f))
    valid=[r for r in raw if r['source'] in MODES and r['policy']=='lookahead']
    out={}
    for group,options in [('main',MODES),('simple',('first','mode','recent','cache')),
          ('learned',[k for k in MODES if k.startswith('direct-')]),
          ('short',[k for k in MODES if k.startswith('short-')]),
          ('large',[k for k in MODES if k.startswith('large')])]:
        winner=min((r for r in valid if r['source'] in options),
                   key=lambda r:(-float(r['hit']),float(r['path_nats']),float(r['query_delta'])))
        out[group]=Offer(winner['source'],winner['ledger'])
    return out

def declared():
    choices=selections()
    star=choices['main']
    plans={**choices,'base':Offer('base','wait'),'oracle':Offer('oracle',star.ledger),
           'oracle-wait':Offer('oracle','wait'),'static':Offer(star.source,'wait','static')}
    for k in ('half','full','guarantee','greedy'):plans['policy-'+k]=replace(star,policy=k)
    for k in LEDGERS:plans['ledger-'+k]=replace(star,ledger=k)
    for k in MODES+SUPPLEMENT:plans['source-'+k]=replace(star,source=k)
    for d in (.005,.01):
        for k in ('main','simple','learned','short','large','ledger-wait','policy-half'):
            plans[k+'-'+('%03d'%int(round(1000*d)))]=replace(plans[k],delta=d)
    existing=PHRASE/'selection.json'
    values={k:asdict(v) for k,v in plans.items()}
    if existing.exists():assert values==json.loads(existing.read_text())
    write_json(existing,values)
    return plans

def evaluate(part,seed):
    rows=collected(part,seed)
    names=declared()
    log={}
    for label,plan in names.items():
        score=score_offer(rows,plan)
        assert np.all(score['peak']<=plan.delta+1.e-8)
        log[label]=score
    for label in ('policy-half','policy-full','policy-guarantee'):
        for field in ('hit','accepted','proposed'):
            assert np.array_equal(log['main'][field],log[label][field])
    group=np.asarray([r['group'] for r in rows])
    meta=dict(doc=np.asarray([r['doc'] for r in rows]),group=group,
              tokens=np.asarray([len(r['gold']) for r in rows]),queries=np.asarray([len(r['paths']) for r in rows]),
              length=np.asarray([r['length'] for r in rows]))
    if part=='books':
        file=Path('confirmation')/f'source-{seed}'/'cbt-original.npz'
        with np.load(file) as old:
            prior=np.argsort(old['doc'])
            ix=np.argsort(meta['doc'])
            assert np.array_equal(meta['doc'][ix],old['doc'][prior])
            assert np.array_equal(log['main']['base'][ix],old['correct'][0,prior])
            diff=np.max(np.abs(log['main']['native_nll'][ix]-old['nll'][0,prior]))
            assert diff<1.e-3,diff
    packed={k:np.stack([v[k] for v in log.values()]) for k in log['main']}
    np.savez_compressed(PHRASE/f'{part}-{seed}.npz',models=np.asarray(list(names)),**meta,**packed)
    print(part,seed,'n',len(rows),flush=True)
    for name in ('main','base','simple','learned','large','oracle','ledger-wait','policy-half','policy-greedy'):
        s=describe(log[name])
        print(name,*[round(s[k],6) for k in ('hit','proposed','reach','query_delta','error_shock','maximum')],flush=True)

def assembled(part):
    values=[]
    for seed in SEEDS:
        with np.load(PHRASE/f'{part}-{seed}.npz') as f:values.append({k:f[k] for k in f})
    for key in ('doc','group','tokens','length','models'):
        assert all(np.array_equal(values[0][key],v[key]) for v in values)
    names=values[0]['models'].tolist()
    meta={k:v for k,v in values[0].items() if v.ndim==1}
    out={name:{k:np.stack([d[k][j] for d in values]) for k,v in values[0].items() if v.ndim>1} for j,name in enumerate(names)}
    return meta,out

def article_intervals(groups,vals):
    # Resample entire Wikipedia articles with all overlapping or related paragraphs.
    labels=np.unique(groups)
    n=np.asarray([np.sum(groups==k) for k in labels])
    pairs=[('main','ledger-wait','hit'),('main','base','hit'),('main','simple','hit'),
        ('main','policy-half','query_delta'),('main','policy-half','shock'),('main','policy-greedy','hit')]
    rng=np.random.default_rng(907149)
    weights=rng.multinomial(len(labels),np.full(len(labels),1./len(labels)),size=30000)
    rows=[]
    for a,b,k in pairs:
        per=(vals[a][k].astype(float)-vals[b][k].astype(float)).mean(0)
        sums=np.asarray([per[groups==u].sum() for u in labels])
        sims=(weights@sums)/(weights@n)
        lo,hi=np.quantile(sims,[.025,.975])
        rows.append(dict(method=a,reference=b,metric=k,n=len(groups),groups=len(labels),mean=per.mean(),
                         ci95_lo=lo,ci95_hi=hi,positive=int((sums>0).sum()),negative=int((sums<0).sum())))
    return rows

def audit_phrases():
    output=[];grouped=[]
    plans=declared()
    for part in ('books','wikipedia'):
        meta,out=assembled(part)
        for tag,r in out.items():
            summary=describe({k:v.flatten() for k,v in r.items()})
            row=dict(part=part,name=tag,**asdict(plans[tag]),**summary,distinct=len(meta['doc']))
            row.update({str(s):float(np.mean(r['hit'][i])) for i,s in enumerate(SEEDS)})
            row['multi_hit']=float(np.mean(r['hit'][:,meta['tokens']>=2]))
            row['query_nats_per_token']=float((r['native_nll']+r['query_delta']).mean()/meta['tokens'].mean())
            row['native_nats_per_token']=float(r['native_nll'].mean()/meta['tokens'].mean())
            output.append(row)
            if tag in ('main','base','simple','learned','short','large','oracle','ledger-wait','policy-half','policy-greedy'):
                for j in np.unique(meta['group']):
                    mask=meta['group']==j
                    record={k:float(v[:,mask].mean()) for k,v in r.items() if k in
                             ('base','hit','proposed','accepted','accepted_true','query_delta','shock','path_nats')}
                    grouped.append(dict(part=part,name=tag,group=int(j),n=int(mask.sum()),**record))
                print(part,tag,plans[tag].source,plans[tag].ledger,*[round(row[k],6) for k in
                   ('hit','proposed','reach','accepted','query_delta','error_shock','maximum')],flush=True)
        if part=='wikipedia':write_csv(PHRASE/'articles-ci.csv',article_intervals(meta['group'],out))
    write_csv(PHRASE/'summary.csv',output)
    write_csv(PHRASE/'by-document.csv',grouped)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--audit-only',action='store_true')
    ns=args.parse_args()
    if not ns.audit_only:
        for seed in SEEDS:
            for part in ('books','wikipedia'):evaluate(part,seed)
    audit_phrases()
