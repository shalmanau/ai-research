"""Audit shared examples and optimization budgets. Paired inference on contiguous document blocks."""
from train import digest,Config,Decoder,dump,curriculum,build
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
import torch as t
DEPTHS=(3,4,5,6,7,8,9,10,12,16)
SEEDS=(21713,5711,8849)
ARMS=('clock-mix','free-mix','rest-mix','scale-mix','vector-mix','prefix-mix','step-mix','fixed-4','fixed-6','fixed-8')
SCORES=('nll','accuracy','nll_early','nll_late','norm0','norm_rest','turn0','turn_rest')
def fetch(path,arm,seed,N=512):
    stem=f'{arm}-{seed}';cfg=json.load(open(path/(stem+'.json')))
    assert cfg['run']==stem and cfg['seed']==seed and cfg['mode']==arm.split('-')[0]
    net=Decoder(Config(**cfg['config']))
    net.load_state_dict(t.load(path/(stem+'.pt'),map_location='cpu',weights_only=True))
    assert digest(net)==cfg['result']
    if N==512:
        assert cfg['tokens']==16777216 and cfg['config']==vars(Config())
        assert digest(build(seed,Config()))==cfg['initial']
        assert cfg['extra_passes']==sum(r*k for i,k,r in cfg['replays'])
    n=cfg['steps'];b=cfg['batch']
    assert cfg['tokens']==cfg['config']['T']*n*b
    assert cfg['total_calls']==n*(cfg['fixed'] or 6)
    idx=np.random.default_rng(seed+11).permutation(n*b).astype('int64')
    assert hashlib.sha256(idx.tobytes()).hexdigest()==cfg['order']
    ks=curriculum(n,seed+7,cfg['fixed'])
    assert hashlib.sha256(np.array(ks,dtype='<u2').tobytes()).hexdigest()==cfg['schedule']
    # Audit every metric on the recorded fine-grained output.
    metrics={}
    with np.load(path/(stem+'-eval.npz')) as traces:
        rows=list(csv.DictReader(open(path/(stem+'-eval.csv'))))
        assert len(rows)==len(traces.files)
        for row in rows:
            identity=(row['arm'],int(row['k']),int(row['hint']))
            key='-'.join(map(str,identity))
            assert row['run']==stem and identity not in metrics
            x=traces[key].astype('d')
            assert x.shape==(N if identity[0]=='primary' else min(128,N),len(SCORES)) and len(x)==int(row['n'])
            assert np.isfinite(x).all() and (x[:,0]>=0).all() and ((0<=x[:,1])&(x[:,1]<=1)).all()
            np.testing.assert_allclose(x.mean(0),[float(row[k]) for k in SCORES],atol=5e-8)
            metrics[identity]=x
    for d in DEPTHS:
        ref=metrics['primary',d,0 if cfg['mode'] in ['free','fixed'] else d]
        if ('hint',d,d) in metrics:np.testing.assert_allclose(ref[:min(128,N)],metrics['hint',d,d],rtol=1.e-5,atol=1.e-5)
    return cfg,metrics
def compare(path,dest,smoke=False):
    t.set_num_threads(1)
    path=Path(path);dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    seeds=SEEDS[:1] if smoke else SEEDS
    arms=ARMS[:2] if smoke else ARMS
    records={};summary=[];checks=[]
    from tokenizers import Tokenizer
    trained=Tokenizer.from_file(str(path/'stories4096.json'))
    frozen=Tokenizer.from_file('budget/stories4096.json')
    assert json.loads(frozen.to_str())==json.loads(trained.to_str())
    lex=hashlib.sha256(trained.to_str().encode()).hexdigest()
    assert lex==json.load(open(path/'corpus.json'))['tokenizer']
    for seed in seeds:
        same=set();mix=set()
        for arm in arms:
            cfg,metrics=fetch(path,arm,seed,8 if smoke else 512)
            same.add((cfg['initial'],cfg['order']))
            if not cfg['fixed']:mix.add(cfg['schedule'])
            records[arm,seed]=metrics
            cost=cfg['total_calls']+cfg.get('extra_passes',0)
            checks.append(dict(seed=seed,arm=arm,total_tokens=cfg['tokens'],nominal=cfg['total_calls'],actual=cost,
                retries=sum(r for i,k,r in cfg.get('replays',[])),active=cfg['parameters'],seconds=cfg['seconds'],
                result=cfg['result'],initial=cfg['initial'],schedule=cfg['schedule'],order=cfg['order']))
        assert len(same)==1 and len(mix)==1
    print('verified',len(checks),'models',sum(r['total_tokens'] for r in checks),'nominal token exposures')
    def matrix(arm,k,h=None):
        label='primary' if h is None else 'hint'
        if h is None:h=0 if arm=='free-mix' or arm.startswith('fixed') else k
        return np.stack([records[arm,i][label,k,h] for i in seeds])
    rng=np.random.default_rng(332151)
    boot={}
    def interval(x):
        # Paired windows, seed-averaged. Resample chunks of consecutive windows.
        n=x.shape[1];blk=16 if n>=512 else 8 if n>=128 else 2
        y=x.mean(0).reshape(n//blk,blk,-1).mean(1)
        if n not in boot:
            r=len(y);boot[n]=rng.multinomial(r,[1./r]*r,size=30000).astype('d')/r
        return np.quantile(boot[n]@y,[.025,.975],axis=0)
    def split(x):
        return {f'seed_{s}':z for s,z in zip(seeds,x)}
    stats=[];second=[];mismatches=[];hintgrid=[];forced=[]
    def pair(group,method,ref,v,w,dest=second):
        assert v.shape==w.shape
        a=(v[:,:,:2]-w[:,:,:2])*np.array([-1.,100.])
        lo,hi=interval(a)
        for i,k in enumerate(['nll_drop','accuracy_gain_pp']):
            vals=a[:,:,i].mean(1)
            dest.append(dict(group=group,method=method,ref=ref,metric=k,mean=vals.mean(),lo=lo[i],hi=hi[i],
                             seeds_better=int((vals>0).sum()),**split(vals)))
    for arm in arms:
        for k in DEPTHS:
            x=matrix(arm,k)
            lo,hi=interval(x[:,:,:2])
            row=x.mean((0,1))
            stats.append(dict(arm=arm,k=k,**dict(zip(SCORES,row)),nll_lo=lo[0],nll_hi=hi[0],acc_lo=lo[1],acc_hi=hi[1],
                              **split(x[:,:,0].mean(1))))
            if arm not in ('clock-mix',):pair(str(k),'clock-mix',arm,matrix('clock-mix',k),x)
            if arm.startswith('fixed'):
                for (title,d,h) in records[arm,seeds[0]]:
                    if title=='primary' or d!=k:continue
                    vx=np.stack([records[arm,s][title,k,h] for s in seeds])
                    pair(str(k),f'{arm}:{title}:{h}',arm,vx,x[:,:vx.shape[1]],forced)
            elif arm!='free-mix':
                for h in (3,6,9,12):
                    vx=matrix(arm,k,h)
                    hintgrid.append(dict(arm=arm,k=k,shown=h,**dict(zip(SCORES,vx.mean((0,1)))),**split(vx[:,:,0].mean(1))))
                    if k!=h:pair(str(k),arm,'show-'+str(h),x[:,:vx.shape[1]],vx,mismatches)
        for group,ds in [('new',[4,6,8]),('seen',[3,5,7,9]),('extrap',[10,12,16])]:
            avg=lambda key:np.mean([matrix(key,k) for k in ds],axis=0)
            if arm!='clock-mix':pair(group,'clock-mix',arm,avg('clock-mix'),avg(arm))
            if arm not in ('free-mix','clock-mix'):pair(group,arm,'free-mix',avg(arm),avg('free-mix'))
        if arm!='free-mix' and not arm.startswith('fixed'):
            good=np.mean([matrix(arm,k,k) for k in [3,9]],0)
            for name,hints in [('reverse',[9,3]),('constant',[6,6])]:
                wrong=np.mean([matrix(arm,k,h) for k,h in zip([3,9],hints)],0)
                pair('3+9',arm,name,good,wrong,mismatches)
    primary=next(x for x in second if x['group']=='new' and x['method']=='clock-mix' and x['ref']=='free-mix' and x['metric']=='nll_drop')
    print('primary',primary,'passes',not smoke and primary['lo']>0 and primary['seeds_better']==3)
    for k,data in [('audit',checks),('scores',stats),('effects',second),('hints',hintgrid),('paired-hints',mismatches),('fixed',forced)]:
        dump(dest/f'ad-{k}.csv',data)
    for arm in arms:print(arm,np.round([r['nll'] for r in stats if r['arm']==arm],4))
if __name__=='__main__':
    if 'smoke' in sys.argv:compare('reports/budget/package-smoke','reports/budget/compare-smoke',True)
    else:compare('data/learnloop','results')
