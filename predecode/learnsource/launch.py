"""Recompute the designated selection, run calibration and causality checks, then confirm."""
from confirm import *

def smoke():
    heads,arms,policies=final_arms()
    c=Core(21713)
    tr=training(128,c.seed)
    d=donors(tr)
    before=modelcheck(c)
    ptr={k:Pointer(a,c.seed,9.).eval() for k,a in heads.items()}
    ptr['untrained']=ptr['raw']
    term={k:Last(c,a).eval() for k,a in arms.items()}
    run=Runner(c,ptr,term,d,policies)
    x=tr['x'][:3,:40]
    idx=t.tensor([[1,7,10,26],[4,4,10,26],[5,11,14,26]])
    y=x.gather(1,idx+1)
    y[:,2]=t.where(d)[0][0]
    gold=run.batch(x,idx,y,verify=True)
    changed=x.clone()
    changed[:,27:]=t.arange(3,3+x.shape[1]-27)
    again=run.batch(changed,idx,y,verify=True)
    assert t.equal(gold['pred'],again['pred'])
    err=float((gold['lp']-again['lp']).abs().max())
    assert err<1e-5,err
    b=take(tr,slice(0,4))
    run.batch(b['x'],(b['len']-1)[:,None],b['label'][:,None],takeh(b['x'],b['dst'])[:,None],True)
    audit=dict(first=before,future_err=err,dense=run.checks)
    write_json('smoke.json',audit)
    print('preflight passed',len(run.checks),max(r['max_error'] for r in run.checks),err,flush=True)
if __name__=='__main__':
    best=select()
    print('dev selection',best,flush=True)
    if Path('selection.json').exists():assert best==json.loads(Path('selection.json').read_text())
    else:write_json('selection.json',best)
    smoke()
    gc.collect()
    if '--fit-only' in sys.argv:
        heads,arms,_=final_arms()
        for seed in map(int,sys.argv[sys.argv.index('--fit-only')+1:]):
            make_bundle(Core(seed),heads,arms,Path('confirmation')/f'source-{seed}')
            gc.collect()
    elif '--check' not in sys.argv:
        for seed in SEEDS:
            confirm(seed,'stories','confirmation')
            gc.collect()
