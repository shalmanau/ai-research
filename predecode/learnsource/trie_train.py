"""Small calibration or fixed priors, then exact rank projection on the same word proposals."""
from trie_mix import *

PRIOR=('cache','soft','flat','sharp','count','uniform')
SHARES=(.15,.25,.35,.50)
METHODS=('forced','free','unforced','middle','single','smallest')

def write_rows(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def choose(data):
    settings=[]
    net=Weights()
    with t.inference_mode():
        for method in METHODS:
            for prior in (PRIOR if method not in ('single','smallest') else ('cache',)):
                for w in (SHARES if method!='smallest' else (.15,)):
                    q,g=net(data,prior,w)
                    z=arm_value(data,q,g,method,True)
                    settings.append(dict(method=method,prior=prior,alpha=w,
                        nll=float(z['nll'].mean()),hit=float(z['hit'].double().mean())))
    best={}
    for method in METHODS:
        best[method]=min((r for r in settings if r['method']==method),key=lambda r:(r['nll'],-r['hit']))
    target=TRIE/'selection.json'
    if target.exists():assert best==json.loads(target.read_text())
    write_json(target,best)
    write_rows(TRIE/'grid.csv',settings)
    print('fixed selection',best,flush=True)
    return best

def train_all(seed,data):
    n=len(data['doc'])
    weights={}
    models={}
    for name,count,steps in [('once',n//10,8),('repeat',n//10,80),('large',n,80)]:
        for goal in ('forced','free','single'):
            key=name+'-'+goal
            cfg=Fit(goal,count,steps)
            models[key],weights[key]=fit(data,cfg,seed)
    write_json(TRIE/f'fit-{seed}.json',weights)
    return models

@t.inference_mode()
def evaluate(data,chosen,learned):
    fixed=Weights()
    forecasts={}
    def take_arm(label,mode,qg):
        q,alpha=qg
        values=arm_value(data,q,alpha,mode,True)
        forecasts[label]={k:v.numpy() for k,v in values.items()}
    for mode,cfg in chosen.items():
        take_arm('fixed-'+mode,mode,fixed(data,cfg['prior'],cfg['alpha']))
    for mode in ('forced','free','single','unforced','middle'):
        take_arm('plain-'+mode,mode,fixed(data,'cache',.5))
    for label,model in learned.items():
        trained=label.split('-')[-1]
        qg=model(data)
        take_arm(label,trained,qg)
        if trained=='free':take_arm(label+'-projected','forced',qg)
        if trained=='forced':
            for how in ('unforced','single','middle'):
                take_arm(label+'-as-'+how,how,qg)
    target=forecasts['fixed-forced']
    for label,r in forecasts.items():
        if label.endswith(('free','unforced')):continue
        assert np.array_equal(target['hit'],r['hit']),label
    return forecasts

def report(seed,part,data,projections):
    meta=dict(doc=data['doc'].numpy(),topic=data['topic'].numpy())
    packed={k:np.stack([r[k] for r in projections.values()]) for k in next(iter(projections.values()))}
    np.savez_compressed(TRIE/f'{part}-{seed}.npz',models=np.asarray(list(projections)),**meta,**packed)
    brief=[]
    for label,row in projections.items():
        rec=dict(seed=seed,part=part,name=label,n=len(row['hit']),
             **{k:float(v.mean()) for k,v in row.items()},max_extra=float(row['delta'].max()))
        brief.append(rec)
        if label in ('fixed-forced','fixed-free','fixed-single','fixed-smallest','once-forced','repeat-forced',
                    'repeat-free-projected','large-forced','large-free'):
            print(seed,part,label,*[round(rec[key],5) for key in ('nll','hit','chosen','soft','max_extra')],flush=True)
    return brief

def process(seed):
    train=array(trie_records('training',seed))
    deploy=array(trie_records('develop',seed))
    best=choose(deploy) if seed==21713 else json.loads((TRIE/'selection.json').read_text())
    models=train_all(seed,train)
    allrows=report(seed,'develop',deploy,evaluate(deploy,best,models))
    del train,deploy
    for part in ('books','wikipedia'):
        tab=array(trie_records(part,seed))
        allrows+=report(seed,part,tab,evaluate(tab,best,models))
        del tab
    write_rows(TRIE/f'summary-{seed}.csv',allrows)
    print('peak MiB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)

def summarize():
    table=[]
    groups=[]
    for part in ('develop','books','wikipedia'):
        logs=[]
        for seed in SEEDS:
            with np.load(TRIE/f'{part}-{seed}.npz') as f:logs.append({k:f[k] for k in f})
        for v in logs[1:]:
            # The first seed uses in-memory selection order. Later seeds reload a
            # JSON dictionary with sorted keys. Always pair rows by method name.
            ref=logs[0]['models'].tolist()
            names=v['models'].tolist()
            assert len(set(ref))==len(ref) and sorted(ref)==sorted(names)
            order=[names.index(name) for name in ref]
            for key,field in v.items():
                if key=='models' or field.ndim>1:v[key]=field[order]
            for k in ('models','doc','topic'):assert np.array_equal(v[k],logs[0][k])
        for j,label in enumerate(logs[0]['models']):
            columns={k:np.stack([r[k][j] for r in logs]) for k in logs[0] if logs[0][k].ndim>1}
            rec=dict(part=part,name=label,n=len(logs[0]['doc']),
                **{k:float(v.mean()) for k,v in columns.items()},
                max_extra=float(columns['delta'].max()),max_budget=float(columns['bound'].max()))
            rec['base_nll']=rec['nll']-rec['delta']
            for i,seed in enumerate(SEEDS):
                rec['nll_'+str(seed)]=float(columns['nll'][i].mean())
                rec['hit_'+str(seed)]=float(columns['hit'][i].mean())
            table.append(rec)
            if part!='develop' and label in ('fixed-forced','fixed-free','fixed-single','fixed-smallest',
                           'once-forced','repeat-forced','repeat-free-projected','large-forced','large-free'):
                print('combined',part,label,*[round(rec[k],5) for k in ('nll','hit','soft','max_extra')],flush=True)
                for topic in np.unique(logs[0]['topic']):
                    mask=logs[0]['topic']==topic
                    groups.append(dict(part=part,name=label,topic=int(topic),n=int(mask.sum()),
                       **{k:float(columns[k][:,mask].mean()) for k in ('nll','delta','hit','origin','chosen','visible')}))
    write_rows(TRIE/'summary.csv',table)
    write_rows(TRIE/'groups.csv',groups)
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    args.add_argument('--audit-only',action='store_true')
    ns=args.parse_args()
    for seed in ([] if ns.audit_only else ns.seed):
        process(seed)
        gc.collect()
    if all((TRIE/f'summary-{s}.csv').exists() for s in SEEDS):summarize()
