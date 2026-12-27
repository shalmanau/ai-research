"""Fit tiny mixtures and strong one-token comparisons; select all fixed parameters on development."""
from segment_model import *
from segment_extended import choose_frequency,attach_frequency,train_extra,SOURCE_SIZES
from route_collect import collect_routes
import argparse,csv

BUDGETS={'tiny':(128,8),'replay':(128,80),'full':(1280,80)}
KINDS=('token','dual','span','hybrid')
BATCH=16
SUFFIX='substring'
NONLINEAR=('residual-dual','residual-hybrid')

def rows(path,records):
    fields=list(dict.fromkeys(k for r in records for k in r))
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

def vocabulary(y):
    return t.bincount(y.flatten(),minlength=V).double()+.1

def prior_prob(y,counts,omit=False):
    if omit:
        table=t.zeros((len(y),V),dtype=t.float64).scatter_add(1,y,t.ones_like(y,dtype=t.float64))
        return (counts[y]-table.gather(1,y))/(counts.sum()-y.shape[1])
    return counts[y]/counts.sum()

def background(b,cfg):
    if cfg['rate']==0.:return b['temp'][:,:,cfg['power']]
    return (1.-cfg['rate'])*b['temp'][:,:,cfg['power']]+cfg['rate']*b[cfg.get('table','unigram')]

def tune_background(dev,counts=None):
    prior=prior_prob(dev['y'],counts) if counts is not None else 0.
    all_values=[]
    for i,inv in enumerate(POWERS):
        for rate in ((0.,.025,.05,.1,.15,.2,.3,.45,.6,.75) if counts is not None else (0.,)):
            p=(1.-rate)*dev['temp'][:,:,i]+rate*prior
            all_values.append(dict(power=i,rate=rate,inv=inv,nll=float(-p.log().mean())))
    return min(all_values,key=lambda r:r['nll']),all_values

def tune_policy(dev,bg):
    prior=dev['width']>0
    hit=dev['lcp']>0
    valid=prior.any(-1).double()
    options={'cos':(0.,2.5,5.,10.,15.,20.,30.,40.,60.),
             'recency':(2.,4.,8.,12.),'suffix':(.5,1.,2.,3.,5.,20.)}
    grid=[]
    for key,scales in options.items():
        for scale in scales:
            # Restrict conversion to the one or four relevant coordinates.
            if key=='cos':scores=dev['src'][:,:,:,1].float()*(scale/2.5)
            if key=='recency':scores=dev['src'][:,:,:,6].float()*scale
            if key=='suffix':scores=dev['src'][:,:,:,2:6].float().sum(-1)*scale
            q=scores.masked_fill(~prior,-1.e6).softmax(-1).double()
            q=q/q.sum(-1,keepdim=True)
            correct=(q*hit).sum(-1)
            for rate in (0.,.005,.01,.025,.05,.10,.15,.20,.25,.30,.40,.50,.60,.75):
                p=bg+rate*valid*(correct-bg)
                grid.append(dict(kind=key,rate=rate,scale=scale,nll=float(-p.log().mean())))
    top={k:min((e for e in grid if e['kind']==k),key=lambda r:r['nll']) for k in options}
    return top,grid

def tune(train,dev,seed,folder):
    pure,grid=tune_background(dev)
    grids=[dict(prior=0,**e) for e in grid]
    counted={}
    for n in (128,1280):
        counts=vocabulary(train['y'][:n])
        counted[n],grid=tune_background(dev,counts)
        grids.extend(dict(prior=n,**e) for e in grid)
    rows(folder/f'calibration-{seed}.csv',grids)
    bg=background(dev,pure)
    opt,global_grid=tune_policy(dev,bg)
    dev['unigram']=prior_prob(dev['y'],vocabulary(train['y']))
    bg_freq=background(dev,counted[1280])
    alt,grid=tune_policy(dev,bg_freq)
    rows(folder/f'cache-{seed}.csv',[dict(prior=0,**e) for e in global_grid]+[dict(prior=1280,**e) for e in grid])
    best=dict(calibrated=pure,unigram128=counted[128],unigram1280=counted[1280],static=opt,
              count_static=min(alt.values(),key=lambda z:z['nll']))
    best.update(choose_frequency(dev,seed,folder))
    write_json(folder/f'selection-{seed}.json',best)
    print('selection',seed,best,flush=True)
    return best

def unrestricted(b):
    # Same keys, weights and word-boundary features. A span now ignores word boundaries.
    return dict(b,width=t.where(b['width']>0,DIST.clamp(1,L).byte()[None],0))

def create_head(mode,seed):
    t.manual_seed(seed+7)
    if mode.startswith('residual-'):return ResidualCache(mode.split('-')[-1])
    return CacheMixture('hybrid' if mode==SUFFIX else mode)

def fit(train,calibration,model,budget,seed,lr=.08):
    tic=time.monotonic()
    if model in NONLINEAR and lr==.08:lr=.035
    head=create_head(model,seed)
    opt=t.optim.AdamW(head.parameters(),lr=lr,weight_decay=.01)
    n,steps=BUDGETS[budget]
    count=steps*BATCH
    rng=np.random.default_rng(seed+46846)
    order=np.concatenate([rng.permutation(n) for _ in range(math.ceil(count/n))])[:count].reshape(-1,BATCH)
    bg=background(train,calibration)
    hist=[]
    for j,chosen in enumerate(order):
        batch=take(train,chosen)
        if model==SUFFIX:batch=unrestricted(batch)
        policy=head(**visible_only(batch))
        if model in ('token','dual','residual-dual'):
            q,g,_=policy
            correct=(q*(batch['lcp']>0)).sum(-1)
            loss=-((1-g)*bg[chosen]+g*correct).log().mean()
        else:loss=train_nll(batch,policy,bg[chosen]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        hist.append([j+1,float(loss.detach()),float(grad)])
    report=dict(seed=seed,kind=model,budget=budget,windows=n,steps=steps,batch=BATCH,order=rowhash(order),
                lr=lr,history=hist,parameters=sum(p.numel() for p in head.parameters()),sha=digest(head),
                weights={k:v.tolist() for k,v in head.state_dict().items()},seconds=time.monotonic()-tic)
    print('fit',model,budget,round(report['seconds'],2),round(hist[-1][1],5),peak(),flush=True)
    return head.eval(),report

def train_methods(train,chosen,seed,folder):
    train['unigram']=prior_prob(train['y'],vocabulary(train['y']),omit=True)
    counts={}
    for n in (128,1280):counts[n]=vocabulary(train['y'][:n])
    metadata=dict(model=seed,torch=t.__version__,entry=PAIR,context=QUERY,
                  counts={n:(v-.1).round().int().tolist() for n,v in counts.items()},records={})
    systems={}
    for budget in BUDGETS:
        for mode in KINDS+((SUFFIX,)+NONLINEAR if budget=='full' else ()):
            label=budget+'-'+mode
            systems[label],metadata['records'][label]=fit(train,chosen['calibrated'],mode,budget,seed)
    for mode in KINDS+NONLINEAR:
        label='counts-'+mode
        systems[label],metadata['records'][label]=fit(train,chosen['unigram1280'],mode,'full',seed)
    from posterior_update import estimate
    base=background(train,chosen['calibrated'])
    for mode in ('token','hybrid'):
        for budget,(n,steps) in BUDGETS.items():
            label='post-'+budget+'-'+mode
            systems[label],metadata['records'][label]=estimate(train,base,mode,budget,seed,n,steps,BATCH)
            assert metadata['records'][label]['order']==metadata['records'][budget+'-'+mode]['order']
        label='diag-tiny-'+mode
        systems[label],metadata['records'][label]=estimate(train,base,mode,'tiny',seed,128,8,BATCH,True)
        for rate in (.2,.4):
            label=f'adam{int(rate*100)}-tiny-'+mode
            systems[label],metadata['records'][label]=fit(train,chosen['calibrated'],mode,'tiny',seed,rate)
    train_extra(train,chosen,systems,metadata['records'],seed,fit,background,BUDGETS)
    write_json(folder/f'models-{seed}.json',metadata)
    return systems,counts

def load_systems(seed,folder):
    cfg=json.loads((folder/f'selection-{seed}.json').read_text())
    saved=json.loads((folder/f'models-{seed}.json').read_text())
    counts={int(k):t.tensor(v,dtype=t.float64)+.1 for k,v in saved['counts'].items()}
    systems={}
    for label,info in saved['records'].items():
        model=create_head(info['kind'],seed)
        model.load_state_dict({k:t.tensor(v) for k,v in info['weights'].items()})
        assert digest(model)==info['sha'],label
        systems[label]=model.eval()
    return cfg,systems,counts

def options(b,chosen,systems,counts):
    actual=b['temp'][:,:,0]
    zero=policies_fixed(visible_only(b),'none',0.,0.)
    yield 'raw',b,zero,actual
    q,g,f=policies_fixed(visible_only(b),'cos',.15,20.)
    yield 'untuned-token',b,(q,g,f),actual
    yield 'untuned-span',b,(q,g,t.ones_like(f)),actual
    plain=background(b,chosen['calibrated'])
    yield 'temperature',b,zero,plain
    for name,cfg in chosen['static'].items():
        q=policies_fixed(visible_only(b),name,cfg['rate'],cfg['scale'])
        yield 'static-'+name,b,q,plain
    fixed=min(chosen['static'].values(),key=lambda d:d['nll'])
    q,g,f=policies_fixed(visible_only(b),fixed['kind'],fixed['rate'],fixed['scale'])
    yield 'static-span',b,(q,g,t.ones_like(f)),plain
    for n in (128,1280):
        b['unigram']=prior_prob(b['y'],counts[n])
        mixed=background(b,chosen[f'unigram{n}'])
        yield f'unigram-{n}',b,zero,mixed
    cfg=chosen['count_static']
    q=policies_fixed(visible_only(b),cfg['kind'],cfg['rate'],cfg['scale'])
    yield 'counts-static',b,q,mixed
    tables={key:background(b,chosen[key]) for key in SOURCE_SIZES}
    for key,prior in tables.items():
        yield key+'-fixed',b,zero,prior
    for label,model in systems.items():
        context=unrestricted(b) if label.endswith(SUFFIX) else b
        prior=tables.get(label.split('-')[0],mixed if label.startswith('counts-') else plain)
        q,g,f=model(**visible_only(context))
        yield label,context,(q,g,f),prior
        if label in ('full-token','counts-token','full-hybrid','counts-hybrid'):
            yield label+'-as-span',context,(q,g,t.ones_like(f)),prior
            if label.endswith('hybrid'):
                yield label+'-as-token',context,(q,g,t.zeros_like(f)),prior

@t.no_grad()
def score(data,chosen,systems,counts,folder,seed,part):
    tic=time.monotonic()
    attach_frequency(part,data,chosen)
    byname={}
    for i in range(0,len(data['y']),48):
        b=take(data,slice(i,i+48))
        base=b['temp'][:,:,0]
        native=F.pad(base.log().cumsum(-1),(1,0))
        for name,context,policy,bg in options(b,chosen,systems,counts):
            raw,safe=score_paths(context,policy,bg)
            if name=='raw':
                t.testing.assert_close(raw,native,rtol=0.,atol=1.e-10)
                t.testing.assert_close(safe,native,rtol=0.,atol=1.e-10)
            q,g,f=policy
            values=dict(gate=g.double().mean(-1),long=(g*(q*f*(context['width']>1)).sum(-1)).double().mean(-1))
            for pre,path in [('plain',raw),('safe',safe)]:
                nll=-path.diff(dim=-1)
                max_extra=((native-path)[:,1:]/t.arange(1,T+1)).amax(-1)
                values[pre]=nll.mean(-1)
                values[pre+'_max']=max_extra
                values[pre+'_early']=nll[:,:32].mean(-1)
                values[pre+'_repeat']=(nll*b['previous']).sum(-1)
                values[pre+'_cont']=(nll*b['continuation']).sum(-1)
            byname.setdefault(name,[]).append({k:v.numpy() for k,v in values.items()})
        if (i+48)%192==0:
            print('scoring',part,i+48,round(time.monotonic()-tic,2),peak(),flush=True)
    arrays={}
    for key in next(iter(byname.values()))[0]:
        arrays[key]=np.stack([np.concatenate([r[key] for r in blocks]) for blocks in byname.values()])
    reps=data['previous'].sum(-1).numpy()
    cont=data['continuation'].sum(-1).numpy()
    meta=dict(topic=data['topic'].numpy(),repeat=reps,cont=cont,systems=np.array(list(byname)))
    dest=folder/f'{part}-{seed}.npz'
    np.savez_compressed(dest,**meta,**arrays)
    summary=[]
    for i,name in enumerate(byname):
        rec=dict(seed=seed,part=part,name=name,n=len(cont),gate=arrays['gate'][i].mean(),long=arrays['long'][i].mean())
        for pre in ('plain','safe'):
            rec[pre]=arrays[pre][i].mean()
            rec[pre+'_max']=arrays[pre+'_max'][i].max()
            rec[pre+'_early']=arrays[pre+'_early'][i].mean()
            rec[pre+'_repeat']=arrays[pre+'_repeat'][i].sum()/reps.sum()
            rec[pre+'_new']=(arrays[pre][i].sum()*T-arrays[pre+'_repeat'][i].sum())/(len(reps)*T-reps.sum())
            rec[pre+'_cont']=arrays[pre+'_cont'][i].sum()/cont.sum()
        summary.append(rec)
        print('score',part,seed,name,*[round(rec[k],6) for k in ('plain','safe','safe_max','long')],flush=True)
    seconds=time.monotonic()-tic
    print('scored',part,seed,round(seconds,2),peak(),flush=True)
    rows(folder/f'{part}-{seed}.csv',summary)
    return dict(n=len(cont),seconds=seconds,sha=sha(dest),peak=peak())

def prepare(c,folder):
    seed=c.seed
    # Frequencies need only token IDs. Extract the training table after the development
    # temperature is fixed, so unselected powers never consume model time in training.
    dev,dd=material(c,'dev')
    targets=t.from_numpy(load('segment-train')['tokens'][:,1:]).long()
    best=tune({'y':targets},dev,seed,folder)
    extra=sorted({best[k]['power'] for k in ('calibrated','unigram1280','local','corpus')})
    train,dt=material(c,'train',extra=extra)
    assert t.equal(targets,train['y'])
    collect_routes(train,best,seed,'train')
    collect_routes(dev,best,seed,'dev')
    attach_frequency('train',train,best)
    models,counts=train_methods(train,best,seed,folder)
    del train
    gc.collect()
    stats=score(dev,best,models,counts,folder,seed,'dev')
    stats.update(train_features=dt,dev_features=dd,digest=c.base.base_digest)
    write_json(folder/f'fit-time-{seed}.json',stats)
    del dev
    gc.collect()

def run(seed,parts,folder):
    c=Core(seed)
    folder.mkdir(exist_ok=True)
    if 'dev' in parts:prepare(c,folder)
    if not set(parts)-{'dev'}:return
    chosen,systems,counts=load_systems(seed,folder)
    assert c.base.base_digest==json.loads((folder/f'fit-time-{seed}.json').read_text())['digest']
    extra=sorted({chosen[k]['power'] for k in ('calibrated','unigram128','unigram1280','local','corpus')})
    for part in parts:
        if part=='dev':continue
        materialized,secs=material(c,part,extra=extra)
        stats=score(materialized,chosen,systems,counts,folder,seed,part)
        stats.update(features=secs,digest=c.base.base_digest)
        write_json(folder/f'{part}-time-{seed}.json',stats)
        if not part.startswith('parallel-'):
            collect_routes(materialized,chosen,seed,part)
        del materialized
        gc.collect()
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--seed',nargs='+',type=int,default=[21713])
    args.add_argument('--part',nargs='+',default=['dev'])
    arg=args.parse_args()
    for seed in arg.seed:run(seed,arg.part,SEG)
