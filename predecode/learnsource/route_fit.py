"""All source-group interventions use the same frozen inputs, optimizer orders and test tables."""
from route_model import *
import argparse,csv

EVAL=('dev','books','wiki','stories')

def writer(path,records):
    fields=list(dict.fromkeys(k for r in records for k in r))
    with open(path,'w') as f:
        out=csv.DictWriter(f,fieldnames=fields)
        out.writeheader();out.writerows(records)

def prepare(seed):
    tic=time.monotonic()
    log={};cost=[];models={}
    trace=read_trace(seed,'train')
    heads=json.loads((SEG/f'models-{seed}.json').read_text())['records']
    for budget,n in SIZES.items():
        data=load('segment-train',n)
        topics=data['topic']
        for split in SPLITS:
            tag=budget+'-'+split
            table_start=time.monotonic();cpu=time.process_time()
            count=training_data(data['tokens'],topics,split)
            b=design(data['tokens'],trace,count)
            elapsed=time.monotonic()-table_start;cpu=time.process_time()-cpu
            assignment=folds(topics,split)
            sizes=np.unique(assignment,return_counts=True)[1]
            exposure=int(n*len(sizes)-n) if split!='window' else n
            use=dict(budget=budget,seed=seed,group=split,observations=n,targets=n*T,
                total_table_read_windows=exposure,table_seconds=elapsed,table_cpu=cpu,
                fold_sizes_sha=rowhash(sizes),assignment_sha=rowhash(assignment))
            for arm in ARMS:
                label=tag+'-'+arm
                model,record=train(seed,arm,b)
                assert record['order']==heads[budget+'-token']['order']
                models[label]=model
                log[label]=dict(**record,group=split)
                cost.append(dict(**use,arm=arm,seconds=record['seconds'],cpu=record['cpu'],
                    steps=record['steps'],parameters=record['parameters'],sha=record['sha'],order=record['order']))
            print('fit mixture',seed,tag,round(time.monotonic()-tic,2),peak(),flush=True)
            del b
    writer(ROUTE/f'cost-{seed}.csv',cost)
    write_json(ROUTE/f'models-{seed}.json',dict(seed=seed,features=list(FIELDS+HISTORY),models=log))
    return models

def restore(seed):
    log=json.loads((ROUTE/f'models-{seed}.json').read_text())
    out={}
    for name,r in log['models'].items():
        model=Mixer(r['arm'],seed)
        model.load_state_dict({k:t.tensor(v,dtype=t.double) for k,v in r['weights'].items()})
        assert digest(model)==r['sha']
        out[name]=model.eval()
    return out

@t.inference_mode()
def evaluate(seed,models,part):
    trace=read_trace(seed,part)
    store=load('segment-'+part)
    out={}
    seconds=time.monotonic()
    with np.load(SEG/f'{part}-{seed}.npz') as prev:
        assert np.array_equal(prev['topic'],store['topic'])
        expected=prev['plain'][prev['systems'].tolist().index('raw')]
        observed=-np.log(trace['details'][:,:,0]).mean(1)
        np.testing.assert_allclose(observed,expected,rtol=0.,atol=1.e-9)
    for budget,n in SIZES.items():
        freq=CountSource(load('segment-train',n)['tokens'])
        pred=apply_table(freq,store['tokens'])
        batch=design(store['tokens'],trace,pred)
        for tag in sorted(models):
            if tag.startswith(budget+'-'):out[tag]=score(models[tag],batch)
        del freq,pred,batch
    fields={k:np.stack([r[k] for r in out.values()]) for k in next(iter(out.values()))}
    # Only the descriptive mean weight per window is compacted. Scores and bounds are float64.
    fields['mixture']=fields['mixture'].astype(np.float16)
    path=ROUTE/f'{part}-{seed}.npz'
    np.savez_compressed(path,names=np.array(list(out)),topic=store['topic'],**fields)
    write_json(ROUTE/f'score-{part}-{seed}.json',dict(seed=seed,part=part,rows=len(store['tokens']),
        seconds=time.monotonic()-seconds,sha=sha(path),peak=peak()))
    for name,row in out.items():
        if name.endswith('-post'):
            print('score',seed,part,name,*[round(float(row[k].mean()),6) for k in ('plain','safe')],flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    args.add_argument('--part',nargs='+',default=list(EVAL))
    args.add_argument('--restore',action='store_true')
    ns=args.parse_args()
    for current in ns.seed:
        if not ns.restore:prepare(current)
        weights=restore(current)
        for part in ns.part:evaluate(current,weights,part)
