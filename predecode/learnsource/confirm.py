"""Frozen confirmatory recipe. All exploration artifacts and selection are isolated from test outcomes."""
from validate_core import *
from matched import additional
import argparse

def primary_arms():
    heads={
        'raw':Mix('raw',1.),'center':Mix('center',1.),'global':Mix('global',1.),
        'global85':Mix('global',.85),'direct':Mix('global',.85,.1),
        'donate':Mix('target',.85),'directD':Mix('target',.85,.1),
        'wrongD':Mix('target',.85,-.1),'attenuate':Mix('uniform',.85),
        'large':Mix('global',1.,n=1280),'largeDirect':Mix('global',.85,.1,n=1280),
        'largeD':Mix('target',.85,n=1280),'largeCenter':Mix('center',1.,n=1280),
    }
    heads={k:replace(a,exposures=1280) for k,a in heads.items()}
    terms={'pairedCE':Arm('rename'),'response':Arm('contrast',strength=.1),
           'cp-adapt':Arm('pointmix'),'large-CE':Arm('rename',n=1280),'large-CP':Arm('pointmix',n=1280)}
    policies=[
        Policy('raw','raw'),Policy('center','center'),
        Policy('shiftAtTest','raw',bias='center'),Policy('removeAtTest','center',bias='raw'),
        Policy('untrainedShift','untrained',bias='center'),
        Policy('global','global'),Policy('global85','global85'),Policy('direct','direct'),
        Policy('restricted','donate','target'),Policy('restrictedDirect','directD','target'),
        Policy('restrictedWrong','wrongD','target'),Policy('massMatched','attenuate','uniform'),
        Policy('moveRule','donate','uniform'),Policy('removeRule','donate','global'),
        Policy('addRule','global85','target'),Policy('constantRule','global85','target',bias='max'),
        Policy('large','large'),Policy('largeDirect','largeDirect'),Policy('largeRestricted','largeD','target'),
        Policy('largeCenter','largeCenter'),
        Policy('minimum','donate','project'),Policy('minimumDirect','direct','project'),
        Policy('minimumGlobal','global','project'),Policy('fixedTransfer','donate','maxshare')]
    return heads,terms,policies

def select():
    # Identical selection procedure for the proposed and control families.
    with open('mass-dev/calibration.csv') as f:rows=list(csv.DictReader(f))
    for r in rows:
        for k in set(r)-{'name','bias'}:r[k]=float(r[k])
    eligible=[r for r in rows if r['guard_cost']<=.02 and r['clean']>=.5234375-.02]
    best={}
    for kind in ('global','target','uniform','center'):
        options=[r for r in eligible if r['name'].split('-')[0]==kind]
        if options:best[kind]=min(options,key=lambda r:(-r['alias'],-r['clean'],r['alias_nll']))
    return best

def final_arms():
    heads,terms,policies=primary_arms()
    choices=json.loads(Path('selection.json').read_text())
    for family,r in choices.items():
        a,supplied,src,_,_=r['name'].split('-')
        selected=Mix(a,float(supplied)/100,float(src)/100,exposures=1280)
        for dose,n in [('small',128),('large',1280)]:
            plan=replace(selected,n=n)
            tag=f'{dose}-{family}-cal'
            model=next((key for key,v in heads.items() if v==plan),tag)
            heads[model]=plan
            policies.append(Policy(tag,model,'global',bias=r['bias'],threshold=r['threshold']))
    return heads,terms,policies

def confirm(seed,run,root):
    heads,terms,policies=final_arms()
    folder=Path(root)/f'source-{seed}'
    c=Core(seed)
    pp,tm,d=make_bundle(c,heads,terms,folder)
    pp['untrained']=Pointer(heads['raw'],seed,pp['raw'].center).eval()
    extra,rand=additional(c,pp,d,folder)
    policies+=extra
    if run=='stories':
        engine=Runner(c,pp,tm,d,policies,rand)
        manifest=dict(names=engine.names,heads={k:asdict(v) for k,v in heads.items()},
                      arms={k:asdict(v) for k,v in terms.items()},policies=[asdict(v) for v in policies])
        write_json(folder/'manifest.json',manifest)
        for part,alias in [('test',True),('test',False),('many',True),('many',False),('guard',False)]:
            tag='guard' if part=='guard' else part+('-alias' if alias else '-clean')
            if (folder/(tag+'.npz')).exists() and (folder/(tag+'.json')).exists():continue
            if part=='guard':guard_set(engine,folder)
            else:stories(engine,folder,part,alias)
    else:
        subset={'raw','center','shiftAtTest','global','direct','restricted','restrictedDirect',
                'largeDirect','largeRestricted','constantRule','addRule'}
        subset.update(v.tag for v in policies if v.tag.endswith('-cal'))
        subset.update(('minimum','minimumDirect','minimumGlobal','fixedTransfer'))
        subset.update(v.tag for v in extra if v.tag.endswith(('003','005','010','equalAcc','equalCost')))
        engine=Runner(c,pp,{k:v for k,v in tm.items() if k in ('large-CP','cp-adapt')},
                      d,[v for v in policies if v.tag in subset])
        for mode in run.split(','):
            p=folder/f'cbt-{mode}.npz'
            if p.exists() and p.with_suffix('.json').exists():continue
            book_set(engine,folder,mode)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='stories')
    parser.add_argument('--seed',type=int,nargs='+',default=list(SEEDS))
    parser.add_argument('--out',default='confirmation')
    args=parser.parse_args()
    if args.run=='select':
        best=select();print(best);write_json('selection.json',best)
    else:
        for seed in args.seed:
            confirm(seed,args.run,args.out)
            gc.collect()
