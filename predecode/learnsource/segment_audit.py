"""Aggregate over independent texts, keeping all three fixed base networks paired within a text."""
from segment_fit import *

PARTS=('dev','books','wiki','stories')

def text_topics(part,topics):
    """Two lines of an equation in 'Constant k filter' match the top-level heading regexp."""
    if part!='wiki':return topics
    names=json.loads((SEG/'material.json').read_text())['wiki_titles']
    if names[27:30]!=['Constant k filter','1 rad / s and a nominal impedance k','1 henry and capacitance C']:
        return topics
    grouped=np.where(np.isin(topics,[28,29]),27,topics)
    assert len(np.unique(grouped))==60
    return grouped

def loaded(part):
    traces=[]
    for seed in SEEDS:
        path=SEG/f'{part}-{seed}.npz'
        info=SEG/(f'fit-time-{seed}.json' if part=='dev' else f'{part}-time-{seed}.json')
        assert json.loads(info.read_text())['sha']==sha(path)
        with np.load(path) as a:traces.append({k:a[k] for k in a})
    for key in ('systems','topic','repeat','cont'):
        assert all(np.array_equal(a[key],traces[0][key]) for a in traces)
    meta={k:a for k,a in traces[0].items() if a.ndim==1}
    packed={k:np.stack([a[k] for a in traces]) for k,a in traces[0].items() if a.ndim==2}
    assert all(np.isfinite(v).all() for v in packed.values())
    assert packed['safe_max'].max()<=DELTA+1.e-9
    assert np.min(packed['safe'])>0 and np.min(packed['plain'])>0
    return meta,packed

def single(label):
    return label.endswith('-as-token') or not any(word in label for word in ('hybrid','span','substring'))

def comparison_families(names):
    return {
        'all':[i for i,k in enumerate(names) if single(k)],
        'original':[i for i,k in enumerate(names) if single(k) and not k.startswith(('local-','corpus-'))],
        'plain':[i for i,k in enumerate(names) if single(k) and not k.startswith(('counts-','unigram-','local-','corpus-'))],
        'short':[i for i,k in enumerate(names) if single(k) and not any(tag in k for tag in ('counts-','full-','replay-','unigram-1280','corpus-'))],
        'off_the_shelf':[i for i,k in enumerate(names) if k.startswith(('temperature','static-','raw','untuned-')) and single(k)],
        'adam_tiny':[i for i,k in enumerate(names) if k in ('tiny-hybrid','adam20-tiny-hybrid','adam40-tiny-hybrid')],
        'small_local':[i for i,k in enumerate(names) if k.startswith('local-tiny-') and '-post-' not in k],
        'spans':[i for i,k in enumerate(names) if k.endswith('-span')],
    }

def locked_choice(meta,packed):
    names=meta['systems']
    groups=comparison_families(names)
    out={}
    for mode in ('plain','safe'):
        out[mode]={}
        for family,ids in groups.items():
            nll=packed[mode].mean(-1)
            best=[ids[j] for j in np.argmin(nll[:,ids],1)]
            out[mode][family]=[str(names[i]) for i in best]
    return out

def lock():
    meta,packed=loaded('dev')
    out=locked_choice(meta,packed)
    name=SEG/'references.json'
    if name.exists():assert out==json.loads(name.read_text())
    write_json(name,out)
    print('validation selections',out,flush=True)
    return out

def group_statistics(part,meta,packed,bootseed=86153):
    topics=text_topics(part,meta['topic'])
    labels,inverse=np.unique(topics,return_inverse=True)
    n=np.bincount(inverse)
    names=meta['systems'].tolist()
    by_topic=[]
    for i,name in enumerate(names):
        for j,k in enumerate(labels):
            if part=='stories':continue
            chunk=inverse==j
            by_topic.append(dict(part=part,name=name,topic=int(k),n=int(n[j]),
                **{a:float(packed[a][:,i,chunk].mean()) for a in ('plain','safe','plain_early','safe_early','long')}))
    with np.load(SEG/'overlap.npz') as details:
        unique=(details[f'{part}_old_24']==0)&(details[f'{part}_train_24']==0)
    estimates=[]
    for i,name in enumerate(names):
        rec=dict(part=part,name=name,windows=len(topics),titles=len(labels))
        for mode in ('plain','safe'):
            field=packed[mode][:,i,:]
            rec[mode]=field.mean()
            rec['disjoint_24']=int(unique.sum())
            if unique.any():rec[mode+'_disjoint_24']=float(field[:,unique].mean())
            rec[mode+'_early']=packed[mode+'_early'][:,i,:].mean()
            rec[mode+'_max']=packed[mode+'_max'][:,i,:].max()
            rec[mode+'_repeat']=packed[mode+'_repeat'][:,i,:].sum()/len(SEEDS)/meta['repeat'].sum()
            rec[mode+'_new']=(field.sum()*T-packed[mode+'_repeat'][:,i,:].sum())/len(SEEDS)/(len(topics)*T-meta['repeat'].sum())
            rec[mode+'_cont']=packed[mode+'_cont'][:,i,:].sum()/len(SEEDS)/meta['cont'].sum()
            rec[mode+'_gain']=packed[mode][:,names.index('raw'),:].mean()-field.mean()
            rec[mode+'_relative_ppl']=math.exp(-rec[mode+'_gain'])
            for j,seed in enumerate(SEEDS):rec[f'{mode}_{seed}']=field[j].mean()
        rec['gate']=packed['gate'][:,i,:].mean()
        rec['long']=packed['long'][:,i,:].mean()
        estimates.append(rec)
        print(part,name,*[round(rec[k],5) for k in ('plain','safe','safe_max','plain_gain','safe_gain')],flush=True)
    return estimates,by_topic

def compare(part,meta,packed,chosen):
    names=meta['systems'].tolist()
    topics=text_topics(part,meta['topic'])
    labels,inverse=np.unique(topics,return_inverse=True)
    n=np.bincount(inverse)
    pairs=[]
    if part in ('wiki','stories'):
        rng=np.random.default_rng(74471)
        weights=rng.multinomial(len(labels),np.full(len(labels),1./len(labels)),size=10000).astype(float)
        weights/=((weights@n)[:,None])
    for mode in ('plain','safe'):
        forecasts=packed[mode]
        oracle={}
        for key,candidate in comparison_families(names).items():
            idx=np.argmin(forecasts[:,candidate].mean(-1),axis=1)
            oracle[('best' if key=='all' else key)+'_test']=[names[candidate[i]] for i in idx]
        def row(labels):
            return np.stack([forecasts[j,names.index(key)] for j,key in enumerate(labels)])
        controls=dict(chosen[mode],**oracle)
        for test in ('tiny-hybrid','replay-hybrid','full-hybrid','counts-hybrid','full-span','counts-span',
                     'full-substring','untuned-span','static-span','full-residual-hybrid','counts-residual-hybrid',
                     'post-tiny-hybrid','post-tiny-token','post-full-hybrid','local-tiny-post-hybrid',
                     'local-tiny-post-token','corpus-full-post-hybrid','corpus-full-residual-hybrid',
                     'local-full-post-hybrid','local-tiny-residual-hybrid'):
            if test not in names:continue
            key=test.split('-')[0]
            alternatives=['all','original','plain','short','off_the_shelf','spans',*oracle,'raw',key+'-token',key+'-dual',
                      key+'-span',key+'-token-as-span',key+'-hybrid-as-token',key+'-residual-dual','full-hybrid','counts-hybrid','full-substring']
            if test.startswith('post-'):
                alternatives+=['adam_tiny','diag-tiny-hybrid','post-tiny-token','post-replay-hybrid',
                    'post-full-hybrid','post-full-token','replay-hybrid','tiny-hybrid','tiny-token',
                    'adam20-tiny-hybrid','adam40-tiny-hybrid','adam20-tiny-token','adam40-tiny-token']
            if test.startswith(('local-','corpus-')):
                alternatives+=['small_local','local-fixed','corpus-fixed']+[k for k in names if k.startswith(('local-','corpus-'))]
            for ctrl in dict.fromkeys(alternatives):
                if ctrl==test or ctrl not in controls and ctrl not in names:continue
                comparison=controls.get(ctrl,[ctrl]*len(SEEDS))
                dif=row(comparison)-forecasts[:,names.index(test)]
                per_text=dif.mean(0)
                summed=np.bincount(inverse,weights=per_text)
                per_group=summed/n
                log=dict(part=part,mode=mode,target=test,ref=ctrl,models='|'.join(comparison),
                  difference=dif.mean(),relative_ppl=math.exp(-dif.mean()),min_seed=dif.mean(1).min(),
                  max_seed=dif.mean(1).max(),groups=len(labels),wins=int((summed>0).sum()),
                  minimum_group=per_group.min(),maximum_group=per_group.max(),
                  min_leave_one_out=((summed.sum()-summed)/(n.sum()-n)).min(),
                  fraction_rows_improved=float((per_text>0).mean()))
                if part in ('wiki','stories'):
                    sim=weights@summed
                    log['lo'],log['hi']=np.quantile(sim,[.025,.975])
                pairs.append(log)
    return pairs

def cost_records():
    records=[];times=[]
    for seed in SEEDS:
        fit=json.loads((SEG/f'fit-time-{seed}.json').read_text())
        models=json.loads((SEG/f'models-{seed}.json').read_text())
        total=0.
        for name,cfg in models['records'].items():
            total+=cfg['seconds']
            repeated=cfg['steps']*cfg['batch']
            tokens=cfg['windows']*T
            records.append(dict(seed=seed,method=name,weights=cfg['parameters'],updates=cfg['steps'],
                unique_windows=cfg['windows'],unique_targets=tokens,processed_windows=repeated,
                processed_targets=repeated*T,prior_labels=tokens if name.startswith('counts-') else cfg.get('prior_windows',0)*T,
                dev_labels=384*T,seconds=cfg['seconds'],order=cfg['order'],sha=cfg['sha']))
        for part in ('train','dev','books','wiki','stories'):
            report=fit if part in ('train','dev') else json.loads((SEG/f'{part}-time-{seed}.json').read_text())
            seconds=fit[part+'_features'] if part in ('train','dev') else report['features']
            times.append(dict(seed=seed,part=part,feature_seconds=seconds,
                  combined_training_seconds=total if part=='train' else 0.,
                  combined_scoring_seconds=report['seconds'] if part!='train' else 0.,
                  peak_mib=report['peak']))
    rows(SEG/'efficiency.csv',records)
    rows(SEG/'time.csv',times)

def audit():
    chosen=lock()
    allrows=[];details=[];diff=[]
    for part in PARTS:
        meta,packed=loaded(part)
        results,topic=group_statistics(part,meta,packed)
        allrows.extend(results);details.extend(topic)
        if part!='dev':diff.extend(compare(part,meta,packed,chosen))
    rows(SEG/'summary.csv',allrows)
    rows(SEG/'by-title.csv',details)
    rows(SEG/'paired.csv',diff)
    cost_records()

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--lock',action='store_true')
    if args.parse_args().lock:lock()
    else:audit()
