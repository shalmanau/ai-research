"""Replays with a fixed maximum cumulative loss on fresh stories and Wikipedia."""
from event import *
from reserve_train import Controller,convert,teach_gate,measure_gate
from dataclasses import fields as attributes

PRICES=(.003,.005,.010)
STUDIES=('fresh-alias','fresh-clean','freshguard','wikipedia')

def from_row(r):
    return Event(**{k.name:(r[k.name]=='True' if k.type==bool else k.type(r[k.name]))
                    for k in attributes(Event) if k.name in r})

def choose_arms():
    with open(REPLAY/'event-grid.csv') as f:raw=list(csv.DictReader(f))
    def select(fn):
        options=[r for r in raw if fn(r)]
        assert options
        return from_row(min(options,key=lambda r:(-float(r['final']),float(r['path_cost']))))
    star=select(lambda r:r['law']=='conditional')
    rival=select(lambda r:r['law']=='uniform')
    with open(REPLAY/'event-joint.csv') as f:raw=list(csv.DictReader(f))
    return star,rival,select(lambda r:r['action'] in ('soft','bayes')),select(lambda r:r['action'] in ('hard','hardbayes'))

def sigmoid_control(net,delta):
    c,pp,d=net
    with open(HERE/'confirmation'/f'source-{c.seed}'/'frontier-dev.csv') as f:raw=list(csv.DictReader(f))
    pool=[r for r in raw if r['group']=='ordinary' and r['model'] in ('global','global85','direct') and float(r['cost'])<=delta]
    q=min(pool,key=lambda r:(-float(r['accuracy']),float(r['cost'])))
    return Rule('free',q['model'],delta,bias=q['bias'] if q['bias']=='max' else float(q['bias']),
                 threshold=float(q['threshold']),power=int(q['power']),cap=pp[q['model']].plan.cap)

def recipe(net):
    star,rival,soft,hard=choose_arms()
    plans={}
    for d in PRICES:
        main=replace(star,delta=d)
        options={'main':main,'uniform-best':replace(rival,delta=d),
                 'short':replace(main,arm='short-direct'),'large':replace(main,arm='largeDirect'),
                 'plain':replace(main,budget='none'),'no-gain':replace(main,earn=False),
                 'single-gate':sigmoid_control(net,d),'soft-tuned':replace(soft,delta=d),
                 'hard-tuned':replace(hard,delta=d),'hard-large':replace(hard,arm='largeDirect',delta=d)}
        # The same discovery gate and signal as main for all these controls.
        if d==.003:
            options.update({'uniform-identical':replace(main,law='uniform'),
                'uniform-short':replace(rival,arm='short-direct'),
                'uniform-large':replace(rival,arm='largeDirect'),
                'uniform-no-gain':replace(rival,earn=False),
                'uniform-plain':replace(rival,budget='none'),
                'uniform-random':replace(rival,cohort='placebo'+rival.cohort),
                'uniform-law':replace(rival,law='conditional'),
                'uniform-bayes':replace(rival,action='bayes'),
                'uniform-hardbayes':replace(rival,action='hardbayes'),
                'uniform-full':replace(rival,action='hard'),
                'uniform-tuned-short':replace(hard,arm='short-direct'),
                'random':replace(main,cohort='placebo'+main.cohort),
                'root-all':Rule('exact','direct',d,.08,'name',finder='root',portion=.75),
                'uniform-all':Rule('exact','direct',d,.02,'signal',finder='all',portion=.25),
                'large-no-gain':replace(main,arm='largeDirect',earn=False),
                'large-plain':replace(main,arm='largeDirect',budget='none')})
            for action in ('soft','hard','bayes','hardbayes','clip','hardclip'):
                options['shared-'+action]=replace(main,action=action)
                options['shared-open-'+action]=replace(main,action=action,fair_route=False)
            for label,share in [('25',-.25),('50',-.50),('75',-.75),('150gap',1.5),('300gap',3.)]:
                options['hard-fixed-'+label]=replace(hard,action='hardbayes',requested_share=share)
            for law in ('uniform','conditional'):
                for k,cut in [('bayes',.20),('hardbayes',.20)]:
                    # An ordinary one-way Bayesian switch to a specialist which receives
                    # both event and copying capabilities, independent of remaining credit.
                    options['joint-'+law+'-'+k]=replace(main,law=law,budget='bayes',goal=cut,
                                                         action=k,fair_route=False)
        else:
            for action in ('soft','hard','bayes','clip'):
                options['shared-'+action]=replace(main,action=action)
        for label,rule in fixed(net,d):
            if d==.003 or label.endswith(('-free','-bayes','-lean')):options[label]=rule
        for label,r in options.items():plans[label+'-'+('%03d'%int(round(1000*d)))]=r
    return plans

def scalar_summary(arr,part,model,seed,p,valid,repeat,novel,score):
    keep=('final','base','final_cost','path_cost','path_accuracy','max_cost','worst','final_alpha',
          'earned','event_total','events','before','affordable','winning','activated','eligible','ever')
    thin={k:score[k] for k in keep if k in score}
    assert (score['correct']<=valid).all()
    for key,mask in [('repeat',repeat),('novel',novel)]:
        thin[key+'_hit']=(score['correct']*mask).sum(1)
    safe=not isinstance(p,Rule) or p.safe
    if safe:assert score['max_cost'].max()<=p.delta+1.e-8
    return thin

def execute(net,part,plans,learned):
    c,pp,d=net
    groups=names(net)
    folder=REPLAY/f'source-{c.seed}'
    tic=time.monotonic()
    arr=replay(net,part,True)
    y=arr['shared']
    valid=np.arange(T)[None,:]<arr['length'][:,None]
    repeat=y['repeat_true']&valid
    novel=repeat&(y['unread_true']>0)
    meta=dict(doc=arr['doc'],length=arr['length'],repeat=repeat.sum(1),novel=novel.sum(1),
        base_acc=((y['true']==y['win'])*valid).sum(1)/arr['length'],
        base_repeat=((y['true']==y['win'])*repeat).sum(1),
        base_novel=((y['true']==y['win'])*novel).sum(1),
        base_nll=-(np.log(y['p_true'])*valid).sum(1)/arr['length'])
    if part=='wikipedia':meta['topic']=load('wikipedia')['topic']
    if part in ('fresh-alias','fresh-clean'):
        src=cases(part,c.seed)
        meta.update(side=src['src']<src['dst'],target=src['label'])
    log={}
    for model,p in plans.items():
        if isinstance(p,Rule):score=play(arr,p,trace=True)
        elif isinstance(p,Controller):
            batch=convert(arr,p.arm,p.group,c.groups)
            score=measure_gate(learned[model],arr,batch,trace=True)
        else:score=run_event(arr,groups,p,trace=True)
        row=scalar_summary(arr,part,model,c.seed,p,valid,repeat,novel,score)
        log[model]=row
        if model.endswith('-003'):
            print(part,model,*[round(float(row[k].mean()),6) for k in ('final','path_cost','path_accuracy')],
                  round(float(row['max_cost'].max()),6),flush=True)
    records={k:np.stack([r.get(k,np.full(len(meta['doc']),np.nan)) for r in log.values()])
             for k in sorted(set(k for r in log.values() for k in r))}
    np.savez_compressed(folder/f'{part}.npz',models=np.asarray(list(log)),**meta,**records)
    print('done',part,round(time.monotonic()-tic,2),round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),flush=True)

def confirm_event(seed):
    net=restored(seed,ALL_ARMS+('short-direct',))
    preflight(net)
    plans=recipe(net)
    folder=REPLAY/f'source-{seed}'
    folder.mkdir(exist_ok=True)
    proposed=Controller('direct','near','path')
    plans['learned-003']=proposed
    chosen={k:dict(family=type(p).__name__,plan=asdict(p)) for k,p in plans.items()}
    manifest=folder/'plans.json'
    if manifest.exists():assert chosen==json.loads(manifest.read_text())
    write_json(manifest,chosen)
    if all((folder/f'{s}.npz').exists() for s in STUDIES):return
    tr=replay((net[0],{'direct':net[1]['direct']},net[2]),'train-pair')
    learned={}
    head,stats=teach_gate(convert(tr,proposed.arm,proposed.group,net[0].groups),seed,proposed)
    if seed==21713:
        initial=json.loads((REPLAY/'p-direct-near-path-80.json').read_text())
        assert initial['output']==stats['output']
    learned['learned-003']=head
    write_json(folder/'gate.json',stats)
    del tr
    for part in STUDIES:
        if not (folder/f'{part}.npz').exists():execute(net,part,plans,learned)
        gc.collect()
if __name__=='__main__':
    for seed in SEEDS:confirm_event(seed)
