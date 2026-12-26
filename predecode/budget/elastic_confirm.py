"""Frozen comparison BI. All parameters stay at their trained values."""
from elastic_eval import *
from elastic_sources import get
import hashlib
ROOT=Path('reports/budget/elastic')
SEEDS=[21713,5711,8849]
def weighted(levels,constant):
    u=sum(levels)/len(levels)
    k=math.floor(u)
    if k==u:return constant[k]
    return (1+k-u)*constant[k]+(u-k)*constant[k+1]
def event_count(levels,name):
    if name.startswith('constant'):
        return int(name.split('-')[-1])
    if name=='same-price':return None
    if name.split(':')[0] in ('sync','clip'):return len(timeline(levels,name.split(':')[0]))
    return sum(k for i,j,k in blocks(levels))
def one(net,table,arm,layout):
    B=len(table);v=table[:,:-1];truth=table[:,1:]
    levels=budgets(layout,3,9,128)
    high=(np.array(levels[1:])==9)
    parts={'all':np.ones_like(high,bool),'cheap':~high,'dear':high,'suffix':np.arange(128)>=96}
    subix={name:t.as_tensor(np.flatnonzero(p),device=table.device) for name,p in parts.items()}
    uniform=arm=='scale-mix'
    states={}
    # Recompute the entire text from scratch for each query budget.
    for k in ((3,6,7,8,9) if layout=='reverse' else (3,4,5,6,9)):
        x=net.begin(v)
        for i in range(k):
            if uniform and i==1:x=x*multiplier(k,net.L)
            x=net.m.advance(x)
        states[k]=net.logits(x)
    merged=teacher(states,levels) if arm!='fixed-6' else states[6]
    ref=merged.log_softmax(-1)
    native=states[6].log_softmax(-1)
    results={}
    def submit(name,logit=None,meas=None):
        if meas is None:meas=metrics(logit,truth,ref,native)
        a=t.stack([meas.index_select(1,q).mean(1) for q in subix.values()],1)
        results[name]=a
        return a
    constant={}
    for k,y in states.items():constant[k]=submit('constant-'+str(k),y)
    results['same-price']=weighted(levels,constant)
    submit('target',merged)
    for scale in [False,True]:
        for rule in ('clip','sync'):
            y=evaluate(net,table,levels,rule,scale)
            submit(rule+':'+str(int(scale)),y)
    if layout!='alternate':
        prefix=Stream(net)
        inputs=net.begin(v)
        left=prefix.add(inputs[:,:97],levels[0])
        assert prefix.storage()==net.kv*net.d*net.depth*2*len(table)*97*levels[0]*inputs.element_size()
        for rule in ('end','rescale','ordinary','linear','sync-nearest','sync-linear','sync'):
            trial=prefix.clone()
            right=trial.add(inputs[:,97:],levels[-1],rule=rule)
            logits=net.logits(t.cat([left,right],1))
            if rule=='sync':
                obs=metrics(logits,truth,ref,native)
                acc=t.stack([obs.index_select(1,q).mean(1) for q in subix.values()],1)
                # Compare floating metrics; top-1 can change on an exact tie.
                err=float((acc[:,:,[0,3,4]]-results['sync:1'][:,:,[0,3,4]]).abs().max())
                assert err<1.e-4,err
            else:submit(rule+':1',logits)
    a=t.stack(list(results.values()),0).cpu().numpy()
    assert np.isfinite(a).all() and (a[...,3:6]>-1.e-5).all()
    return a,dict(methods=list(results),parts=list(subix),metrics=list(METRICS),layout=layout,arm=arm,
                  levels=levels,events=[event_count(levels,k) or 0 for k in results])
@t.inference_mode()
def run(quick=False,dev='cpu',batch=16):
    t.set_num_threads(1)
    dest=ROOT/('smoke' if quick else 'study')
    dest.mkdir(parents=True,exist_ok=True)
    wall=time.monotonic()
    work=[('scale-mix','story'),('scale-mix','news'),('fixed-6','story'),('free-mix','story')]
    if quick:work=[work[0]]
    for arm,domain in work:
        array,info=get(domain)
        if arm!='scale-mix':array=array[:64]
        if quick:array=np.load('cache/budget/pilot.npz')['val'][:2*128+1][np.arange(2)[:,None]*128+np.arange(129)]
        u=t.as_tensor(array.astype('int64'),device=dev)
        for seed in SEEDS[:1] if quick else SEEDS:
            net=load(arm,seed,dev=dev)
            for layout in ['alternate','suffix','reverse']:
                file=dest/f'{arm}-{seed}-{domain}-{layout}.npz'
                if file.exists():
                    with np.load(file) as s:assert len(s['values'][0])==len(u)
                    print('existing',file,flush=True)
                    continue
                tic=time.monotonic()
                cells=[]
                for b in u.split(batch):
                    z,desc=one(net,b,arm,layout)
                    if cells:assert desc==previous
                    else:previous=desc
                    cells.append(z)
                values=np.concatenate(cells,1)
                stamp=hashlib.sha256(array.astype('<u2').tobytes()).hexdigest()
                tmp=file.with_suffix('.part')
                with tmp.open('wb') as f:
                    np.savez_compressed(f,values=values,seed=seed,domain=domain,digest=stamp,**desc)
                tmp.rename(file)
                score=values[:, :, 0 if layout=='alternate' else 3].mean(1,dtype='d')
                print(arm,domain,seed,layout,len(u),round(time.monotonic()-tic,1),round(time.monotonic()-wall,2),
                      'KL',np.round(score[:,3],5),flush=True)
if __name__=='__main__':run('quick' in sys.argv,'cuda:0' if 'gpu' in sys.argv else 'cpu')
