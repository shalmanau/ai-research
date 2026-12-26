"""Online adaptation with pointwise guarantees on every cumulative loss.

The raw distribution p has full support. Decision amounts never depend on the
current target. Only after a decision does the account observe its log return.
"""
from reserve_data import *
from dataclasses import dataclass

@dataclass(frozen=True)
class Rule:
    kind:str
    arm:str='direct'
    delta:float=.003
    cut:float=0.
    variable:str='g'
    bias:object=0.
    threshold:float=0.
    power:int=1
    cap:float=1.
    share:float=1.
    @property
    def hard(self):return self.kind in ('point','lean','rich','full','exact','maxpoint','uncapped')
    @property
    def safe(self):return self.kind not in ('free','uncapped')

def calibrated(o,rule):
    gate=o['gate']
    if rule.bias=='max':
        gate=np.full_like(gate,rule.cap)
    elif rule.bias:
        g=(gate/rule.cap).clip(1.e-10,1-1.e-10)
        gate=rule.cap/(1.+(1/g-1.)*np.exp(-float(rule.bias)))
    if rule.threshold:
        gate=gate*np.minimum(1,o['mass']/rule.threshold)**rule.power
    return gate*o['usable']

def decide(available,request,allowed,required,kind,delta,share=1.):
    # required=+infinity when the candidate already wins. No charge in that case.
    spend=np.minimum(available,share*available)
    w=-np.expm1(-spend)
    if kind=='free':return request
    if kind=='static':return np.minimum(request,-np.expm1(-delta))
    if kind=='bayes':return w*request
    if kind in ('clip','point'):return np.minimum(request,w)
    if kind=='uncapped':return np.where(allowed,request,0.)
    assert kind in ('lean','rich','full','exact','maxpoint')
    valid=allowed&(required<=spend)
    if kind=='maxpoint':return w*allowed
    if kind=='full':return np.where(valid,w,0.)
    needed=-np.expm1(-required)
    if kind=='exact':return np.where(valid,needed,0.)
    valid=valid&(request>=needed)
    value=needed if kind=='lean' else np.minimum(request,w)
    return np.where(valid,value,0.)

def fields(o,rule):
    g=calibrated(o,rule)
    base=o['pmax']
    floor=np.log1p(np.maximum(base-o['pc'],0.))+1.e-7
    minimum=np.where(o['cand']==o['win'],np.inf,floor)
    flags={'g':g,'mass':o['mass'],'signal':o['mass']*g,'point':o['point'],
           'name':o['mark']*o['mass'],'confidence':o['mass']*(o['point']-o['second'])}
    return g,minimum,flags[rule.variable]>=rule.cut

def play(data,rule,request=None,trace=False):
    o,y=split_replay(data,rule.arm)
    req,required,allowed=fields(o,rule)
    if request is not None:req=request
    n,w=required.shape
    valid=np.arange(w)[None,:]<data['length'][:,None]
    S=np.zeros(n)
    alpha=np.zeros_like(req)
    balance=np.zeros_like(req)
    for i in range(w):
        p=S+rule.delta
        value=decide(p,req[:,i],allowed[:,i],required[:,i],rule.kind,rule.delta,rule.share)
        a=np.where(valid[:,i],value,0.).clip(0,1-1.e-13)
        if rule.safe:
            assert np.all(a<=-np.expm1(-p)+1.e-12)
        # Reveal the next token only now. Its label cannot influence the current amount.
        if rule.hard:q=(y['true'][:,i]==o['cand'][:,i]).astype(float)
        else:q=y['q_true'][:,i]
        gain=np.log1p(a*(q/y['p_true'][:,i]-1.))
        S=np.where(valid[:,i],p+gain,S)
        if rule.safe:assert S.min()>-1.e-9,(rule.kind,rule.arm,i,S.min())
        balance[:,i]=S
        alpha[:,i]=a
    # Reconstruct the path a second way to detect accounting errors.
    correct=y['true']==o['win']
    if rule.hard:
        replace=(alpha> -np.expm1(-np.log1p(np.maximum(0.,o['pmax']-o['pc']))))
        top=np.where(replace,o['cand'],o['win'])
        hits=top==y['true']
        q=y['true']==o['cand']
    else:
        hits=(alpha>=y['lo_true'])&(alpha<=y['hi_true'])
        hits=np.where(alpha==0,correct,hits)
        q=y['q_true']
    losses=-np.log1p(alpha*(q/y['p_true']-1.))
    prefix=np.cumsum(losses,1)
    elapsed=np.cumsum(valid,1)
    err=np.max(np.abs(prefix+balance-rule.delta*elapsed))
    assert err<1.e-7,err
    if rule.safe:assert ((prefix-elapsed*rule.delta)<1.e-8).all()
    rows=np.arange(n)
    idx=(rows,data['length']-1)
    result=dict(doc=data['doc'],final=hits[idx],base=correct[idx],final_cost=losses[idx],
        path_cost=prefix[idx]/data['length'],path_accuracy=(hits*valid).sum(1)/data['length'],
        max_cost=(prefix/elapsed).max(1),worst=losses.max(1),final_alpha=alpha[idx],
        paid=alpha.sum(1)/data['length'],candidate=(y['true']==o['cand'])[idx],
        final_price=required[idx],left=balance[idx],max_error=np.full(n,err))
    if trace:
        result.update(prefix=prefix,alpha=alpha,correct=hits&valid,base_correct=correct&valid)
    return result

def short_stats(rows,rule):
    return {**asdict(rule),**{k:float(v.mean()) for k,v in rows.items()
        if k not in ('final_price','doc') and v.ndim==1},
        'maximal':float(rows['max_cost'].max()),
        'exceeded':float((rows['max_cost']>rule.delta+1.e-8).mean())}

def write_csv(name,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(name,'w') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def previous(net,delta,family):
    c,pp,d=net
    info=json.loads((Path('confirmation')/f'source-{c.seed}'/'frontier-selection.json').read_text())
    target=info['picked'][family+'-'+('%03d'%int(round(1000*delta)))]
    key=target['model']
    return Rule('free',key,delta,bias=target['bias'],threshold=target['threshold'],
                power=target['power'],cap=pp[key].plan.cap)

def fixed(net,delta):
    rules=[]
    for group in ('ordinary','largeOrdinary'):
        baseline=previous(net,delta,group)
        for kind in ('free','static','bayes','clip','point','lean','rich'):
            rules.append((group+'-'+kind,replace(baseline,kind=kind)))
    return rules

def grids(key,delta):
    for kind in ('bayes','clip','point','lean','rich'):
        for bias in (0.,1.5,4.,'max'):
            for tau in (0.,.1,.4):
                cap=.85 if key in ('global85','direct','largeDirect','short-direct') else 1.
                yield Rule(kind,key,delta,bias=bias,threshold=tau,cap=cap)
    for kind in ('exact','full','maxpoint'):
        yield Rule(kind,key,delta)
        for variable in ('g','mass','name','signal'):
            for cut in (.005,.02,.08,.2,.4):yield Rule(kind,key,delta,cut,variable)

def analytic_pilot(arms=ALL_ARMS+('short-direct',),delta=.003):
    seed=21713
    net=restored(seed,arms)
    preflight(net)
    dev=replay(net,'dev-alias',True)
    clean=replay(net,'dev-clean')
    bg=replay(net,'guard_dev')
    matched=[]
    for name,r in fixed(net,delta):
        rec=short_stats(play(dev,r),r)
        guard=short_stats(play(bg,r),r)
        cleaner=short_stats(play(clean,r),r)
        matched.append({**rec,'name':name,'ordinary':guard['path_cost'],'max_guard':guard['maximal'],
            'excess_guard':guard['exceeded'],'old':cleaner['final']})
        print(name,r.arm,*[round(matched[-1][k],5) for k in ('final','old','ordinary','max_guard','excess_guard')],flush=True)
    write_csv(REPLAY/'pilot-fixed.csv',matched)
    records=[]
    for key in arms:
        tic=time.monotonic()
        trials=[short_stats(play(dev,r),r) for r in grids(key,delta)]
        records.extend(trials)
        print('arm',key,'%.2fs'%(time.monotonic()-tic),'q',round(trials[0]['candidate'],4),flush=True)
        for kind in ('bayes','clip','point','lean','rich','exact','full','maxpoint'):
            high=max([r for r in trials if r['kind']==kind],key=lambda r:(r['final'],-r['path_cost']))
            print(kind,high['bias'],high['threshold'],high['variable'],high['cut'],
                  *[round(high[k],5) for k in ('final','path_cost','final_cost')],flush=True)
        write_csv(REPLAY/'pilot-candidates.csv',records)
if __name__=='__main__':analytic_pilot()
