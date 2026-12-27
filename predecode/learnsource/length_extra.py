"""Intervene on length only, including a control preserving total probability of copying long."""
from segment_fit import *
from ngram import data_priors

PAIRS={'local':('local-tiny-post-hybrid','local-tiny-post-token'),
       'corpus':('corpus-full-residual-hybrid','corpus-full-residual-dual')}
TRACES={'books':192,'wiki':192,'stories':96}
EDITIONS={f'parallel-{lang}':96 for lang in ('english','german','french','italian')}

def interventions(b,learned,one):
    q,g,f=learned
    p,r,_=one
    legal=b['width']>1
    norm=q.double()*legal
    norm=norm/norm.sum(-1,keepdim=True).clamp_min(1.e-300)
    average=(norm*f).sum(-1,keepdim=True).expand_as(f)
    assert (average>=0.).all() and (average<=1.+1.e-12).all()
    yield 'hybrid',learned
    yield 'hybrid-token',(q,g,t.zeros_like(f))
    yield 'hybrid-span',(q,g,t.ones_like(f))
    yield 'hybrid-average',(q,g,average.clamp_max(1.))
    yield 'token',one
    yield 'token-borrow',(p,r,f)
    yield 'token-span',(p,r,t.ones_like(f))

@t.inference_mode()
def measure(c,chosen,nets,part,n):
    begin=time.monotonic()
    powers=sorted({chosen[k]['power'] for k in PAIRS})
    table,secs=material(c,part,n,extra=powers)
    for key in PAIRS:
        cfg=chosen[key]
        priors=data_priors(part,SOURCE_SIZES[key])
        table[key]=t.from_numpy(priors[cfg['order'],cfg['discount']][:n])
    paths={}
    error=0.
    for i in range(0,n,48):
        b=take(table,slice(i,i+48))
        for key,(a,basic) in PAIRS.items():
            prior=background(b,chosen[key])
            learned=nets[a](**visible_only(b))
            single=nets[basic](**visible_only(b))
            previous=None
            for label,policy in interventions(b,learned,single):
                q,g,f=double_policy(policy)
                long=g*(q*f*(b['width']>1)).sum(-1)
                if label=='hybrid':previous=long
                if label=='hybrid-average':
                    err=float((previous-long).abs().max())
                    assert err<1.e-12
                    error=max(error,err)
                plain,safe=score_paths(b,policy,prior)
                out=t.stack((-plain[:,-1]/T,-safe[:,-1]/T,long.mean(-1)),1)
                paths.setdefault(key+'/'+label,[]).append(out.numpy())
    packed={tag:np.concatenate(values) for tag,values in paths.items()}
    difference=0.
    with np.load(SEG/f'{part}-{c.seed}.npz') as prev:
        ids=prev['systems'].tolist()
        for key,names in PAIRS.items():
            for control,name in zip(('hybrid','token'),names):
                for i,mode in enumerate(('plain','safe')):
                    delta=packed[key+'/'+control][:,i]-prev[mode][ids.index(name),:n]
                    difference=max(difference,float(np.max(np.abs(delta))))
    assert difference<2.e-5,(part,c.seed,difference)
    destination=SEG/f'length-{part}-{c.seed}.npz'
    np.savez_compressed(destination,systems=np.asarray(list(packed)),values=np.stack(list(packed.values())),
        topic=table['topic'].numpy(),difference=difference,error=error)
    print('length',c.seed,part,n,'seconds',round(time.monotonic()-begin,3),'archive delta',difference,'mass delta',error,flush=True)

def report(parts):
    records=[]
    for part in parts:
        values=[]
        for seed in SEEDS:
            with np.load(SEG/f'length-{part}-{seed}.npz') as f:values.append({k:f[k] for k in f})
        for v in values[1:]:
            for key in ('systems','topic'):assert np.array_equal(v[key],values[0][key])
        names=values[0]['systems'].tolist()
        allvalues=np.stack([r['values'] for r in values])
        for j,name in enumerate(names):
            spec,arm=name.split('/')
            obs=allvalues[:,j]
            baseline=allvalues[:,names.index(spec+'/'+arm.split('-')[0])]
            diff=obs-baseline
            records.append(dict(part=part,source=spec,arm=arm,n=obs.shape[1],plain=obs[:,:,0].mean(),safe=obs[:,:,1].mean(),
                 long=obs[:,:,2].mean(),plain_minus_parent=diff[:,:,0].mean(),safe_minus_parent=diff[:,:,1].mean(),
                 minimum_start=diff[:,:,0].mean(1).min(),maximum_start=diff[:,:,0].mean(1).max(),
                 largest_archive_error=max(float(r['difference']) for r in values),
                 largest_mass_error=max(float(r['error']) for r in values)))
    rows(SEG/'length.csv',records)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--parallel',action='store_true')
    args.add_argument('--audit-only',action='store_true')
    cfg=args.parse_args()
    selection=EDITIONS if cfg.parallel else TRACES
    if not cfg.audit_only:
        for seed in SEEDS:
            c=Core(seed)
            chosen,nets,_=load_systems(seed,SEG)
            for part,n in selection.items():measure(c,chosen,nets,part,n)
    finished={**TRACES,**EDITIONS} if all((SEG/f'length-{name}-{s}.npz').exists() for name in EDITIONS for s in SEEDS) else TRACES
    report(finished)
