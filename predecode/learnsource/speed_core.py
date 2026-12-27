"""Small neural adaptation subset with an independently scalable text count table."""
from route_fit import *
from score_text import InferenceCore
from parallel_material import EDITION
import speed_bias

SPEED=HERE/'speed'
EVALUATE=('dev','books','wiki','stories')
TRANSFER=tuple('parallel-'+k for k in EDITION)
NEW=('speed-prose','speed-wiki')

def make_trace(seed,part,n=None):
    """No other calibration inputs or adaptation examples enter this decoder pass."""
    start=time.monotonic();cpu=time.process_time()
    core=InferenceCore(seed)
    chosen=json.loads((SEG/f'selection-{seed}.json').read_text())
    table,features_seconds=material(core,part,n,extra=[chosen['calibrated']['power']])
    out=predictor_arrays(table,chosen)
    costs=dict(seed=seed,n=len(out['obs']),source=part,features_seconds=features_seconds,
         cpu=time.process_time()-cpu,seconds=time.monotonic()-start,peak=peak())
    return out,costs

def prepare_fast(seed):
    trace,life=make_trace(seed,'train',128)
    assert len(trace['obs'])==128
    data=load('segment-train',1280)
    assert len(data['tokens'])==1280
    references=json.loads((ROUTE/f'models-{seed}.json').read_text())['models']
    records={};times=[]
    for split in SPLITS:
        start=time.monotonic();cpu=time.process_time()
        # Scoring extra n-gram rows costs no network calls, and all its time is charged.
        corpus=training_data(data['tokens'],data['topic'],split)
        held=[item[:128] for item in corpus]
        b=design(data['tokens'][:128],trace,held)
        table_seconds=time.monotonic()-start;table_cpu=time.process_time()-cpu
        for arm in ARMS:
            tag='fast-'+split+'-'+arm
            net,record=train(seed,arm,b)
            assert record['order']==references['tiny-'+split+'-'+arm]['order']
            records[tag]=record
            times.append(dict(seed=seed,group=split,arm=arm,n=128,steps=record['steps'],parameters=record['parameters'],
                base_seconds=life['seconds'],base_cpu=life['cpu'],table_seconds=table_seconds,
                table_cpu=table_cpu,update_seconds=record['seconds'],update_cpu=record['cpu']))
        print('fast',seed,split,'table',round(table_seconds,3),'peak',peak(),flush=True)
    # This read is for an additional floating-point comparison, after all fits have finished.
    reference=read_trace(seed,'train')
    gaps={k:float(np.abs(reference[k][:128].astype(float)-v.astype(float)).max()) for k,v in trace.items()}
    for key in trace:
        assert np.array_equal(trace[key][:126],reference[key][:126])
    assert gaps['details']<.002 and gaps['obs']<.005,gaps
    writer(SPEED/f'cost-{seed}.csv',times)
    write_json(SPEED/f'models-{seed}.json',dict(seed=seed,gaps=gaps,life=life,models=records))
    print(seed,'comparison against shared features',gaps,flush=True)

@t.inference_mode()
def prepare_bias(seed):
    reference=read_trace(seed,'train')
    data=load('segment-train',1280)
    systems=restore(seed)
    cpu=time.process_time()
    counts=training_data(data['tokens'],data['topic'],'book')
    batch=design(data['tokens'],reference,counts)
    rec={}
    table=time.process_time()-cpu
    for fold in SPLITS:
        net=systems['full-'+fold+'-post']
        cpu=time.process_time()
        values=speed_bias.fit(net(batch['x']),batch['v'])
        rec[fold]=dict(**values,table_cpu=table,fit_cpu=time.process_time()-cpu)
    write_json(SPEED/f'bias-{seed}.json',rec)

def methods(seed):
    frozen=restore(seed)
    result={name.replace('tiny-','swap-'):model for name,model in frozen.items()}
    records=json.loads((SPEED/f'models-{seed}.json').read_text())['models']
    for name,r in records.items():
        model=Mixer(r['arm'],seed)
        model.load_state_dict({k:t.tensor(v,dtype=t.double) for k,v in r['weights'].items()})
        assert digest(model)==r['sha']
        result[name]=model.eval()
    assert len(result)==3*len(SPLITS)*len(ARMS)
    return result

@t.inference_mode()
def measure(seed,part):
    systems=methods(seed)
    if part in NEW:trace,details=make_trace(seed,part)
    else:
        trace=read_trace(seed,part)
        details=dict(source='shared/'+part,n=len(trace['obs']))
    started=time.monotonic();cpu=time.process_time()
    rows=load('segment-'+part)
    train_ids=load('segment-train')['tokens']
    freq=CountSource(train_ids)
    probabilities=apply_table(freq,rows['tokens'])
    features_=design(rows['tokens'],trace,probabilities)
    results={}
    for name,system in sorted(systems.items()):
        results[name]=score(system,features_)
    frozen=json.loads((SPEED/f'bias-{seed}.json').read_text())
    oracle={}
    for fold in SPLITS:
        source=systems['full-'+fold+'-post'](features_['x'])
        adjusted=speed_bias.fit(source,features_['v'])
        oracle[fold]=adjusted
        for key,fit_ in (('xc',frozen[fold]),('oracle',adjusted)):
            proposal=speed_bias.shifted(source,fit_)
            out=score(lambda _:proposal,features_)
            if key=='oracle':
                assert out['plain'].mean()<=results['full-'+fold+'-post']['plain'].mean()+1.e-10
            results[key+'-'+fold]=out
    base=-np.log(trace['details'][:,:,0]).mean(-1)
    results['raw']=dict(plain=base,safe=base,worst=np.zeros_like(base))
    if part in EVALUATE:
        with np.load(ROUTE/f'{part}-{seed}.npz') as prev:
            labels=prev['names'].tolist()
            assert np.array_equal(prev['topic'],rows['topic'])
            for mode in ('plain','safe','worst'):
                previous=prev[mode]
                for label in results:
                    if label.startswith('full-'):
                        assert np.array_equal(previous[labels.index(label)],results[label][mode])
    if part not in NEW:
        with np.load(SEG/f'{part}-{seed}.npz') as prev:
            labels=prev['systems'].tolist()
            assert np.array_equal(prev['topic'],rows['topic'])
            np.testing.assert_allclose(base,prev['plain'][labels.index('raw')],rtol=0.,atol=1.e-9)
    arrays={k:np.stack([v[k] for v in results.values()]) for k in ('plain','safe','worst')}
    path=SPEED/f'{part}-{seed}.npz'
    np.savez_compressed(path,names=np.array(list(results)),topic=rows['topic'],**arrays)
    rec=dict(seed=seed,part=part,n=len(base),cpu=time.process_time()-cpu,seconds=time.monotonic()-started,
             peak=peak(),trace=details,sha=sha(path),oracle=oracle)
    write_json(SPEED/f'score-{part}-{seed}.json',rec)
    print('scored',seed,part,rec['n'],round(rec['seconds'],3),'peak',peak(),flush=True)
    for label in results:
        if label.endswith('-book-post') or label=='raw':
            print(label,*(round(results[label][k].mean(),6) for k in ('plain','safe')),flush=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=list(SEEDS))
    args.add_argument('--prepare',action='store_true')
    args.add_argument('--part',nargs='+',default=[])
    args.add_argument('--pending',action='store_true')
    request=args.parse_args()
    SPEED.mkdir(exist_ok=True)
    if request.prepare:
        print('bias derivative check',speed_bias.check(),flush=True)
        for seed in request.seed:prepare_fast(seed)
        for seed in request.seed:prepare_bias(seed)
    for part in request.part:
        for seed in request.seed:
            if request.pending and (SPEED/f'score-{part}-{seed}.json').exists():continue
            measure(seed,part)
            gc.collect()
