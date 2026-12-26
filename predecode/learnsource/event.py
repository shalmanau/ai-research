"""Pay for copying by protecting likelihood conditional on a previously seen event."""
from reserve import *

@dataclass(frozen=True)
class Event:
    arm:str='direct'
    delta:float=.003
    cohort:str='other'
    law:str='conditional'
    budget:str='target'
    goal:float=math.log(2.)
    trigger:float=.01
    signal:str='name'
    cut:float=.08
    action:str='exact'
    earn:bool=True
    fair_route:bool=True
    requested_share:float=0.

def event_cost(A,e,target):
    """Smallest proportion mixing P(.|E) needed for S_next >= target on E."""
    return e*np.expm1(np.maximum(0,target-A))/(1.-e).clip(1.e-15)

def event_size(A,e,mass,p):
    w=-np.expm1(-A)
    if p.budget=='target':return np.minimum(w,event_cost(A,e,p.goal))
    if p.budget=='strict':
        amount=event_cost(A,e,p.goal)
        return np.where(amount<=w,amount,0.)
    if p.budget=='soft':return np.minimum(w,mass)
    if p.budget=='fraction':return np.minimum(-np.expm1(-A*p.goal),mass)
    if p.budget=='bayes':return w*np.minimum(1.,mass/p.goal)
    if p.budget=='none':return np.zeros_like(w)
    raise ValueError(p.budget)

def select(A,request,allowed,price,e,mass,p):
    """All decisions are functions of outcomes strictly before the next token."""
    possible=price<=A
    opening=allowed&possible if p.fair_route or p.action=='exact' else allowed
    w=-np.expm1(-A)
    if p.action=='exact':copy=np.where(opening,-np.expm1(-price),0.)
    elif p.action in ('hard','soft'):copy=w*opening
    elif p.action in ('bayes','hardbayes'):copy=w*request*opening
    elif p.action in ('clip','hardclip'):copy=np.minimum(request,w)*opening
    else:raise ValueError(p.action)
    spend=np.where((~opening)&(mass>=p.trigger),event_size(A,e,mass,p),0.)
    return copy.clip(0.,1.-1.e-13),spend.clip(0.,1.-1.e-13)

def run_event(data,groups,p,trace=False):
    key=p.cohort
    o,y=split_replay(data,p.arm)
    members=groups[key]
    where=o[key+'_pick']
    e=o[key+'_mass']
    subset=o['pmax']-o[key+'_delta']/len(members)
    # Subtracting nearly equal probabilities can lose precision only for extremely tiny values.
    assert (subset>=-1.e-12).all() and (e>0.).all() and (e<1.).all()
    subset=subset.clip(0.)
    req,price,allowed=fields(o,Rule('exact',p.arm,p.delta,p.cut,p.signal))
    if p.requested_share<0:
        req=np.full_like(req,-p.requested_share)
    if p.requested_share>0:
        req=np.where(np.isfinite(price),np.minimum(1.,p.requested_share*(-np.expm1(-price))),0.)
    n,w=price.shape
    valid=np.arange(w)[None,:]<data['length'][:,None]
    copy=np.zeros_like(e);event=np.zeros_like(e)
    balance=np.zeros_like(e)
    S=np.zeros(n)
    hard=p.action not in ('bayes','clip','soft')
    inside=y[key+'_true']>0.
    if p.law=='conditional':
        specialist=inside*y['p_true']/e
        best_event=subset/e
    elif p.law=='uniform':
        specialist=y[key+'_true']
        best_event=np.full_like(e,1./len(members))
    else:raise ValueError(p.law)
    expert=(y['true']==o['cand']) if hard else y['q_true']
    ratio_event=specialist/y['p_true']-1.
    ratio_copy=expert/y['p_true']-1.
    for i in range(w):
        A=S+p.delta
        a,b=select(A,req[:,i],allowed[:,i],price[:,i],e[:,i],o['mass'][:,i],p)
        a=a*valid[:,i];b=b*valid[:,i]
        assert np.all(a+b<=-np.expm1(-A)+1.e-11)
        # Observe the current token after both intervention amounts are fixed.
        gain=np.log1p(a*ratio_copy[:,i]+b*ratio_event[:,i])
        if not p.earn:gain=np.where(b>0,np.minimum(gain,0.),gain)
        S=np.where(valid[:,i],A+gain,S)
        assert S.min()>-1.e-9
        copy[:,i]=a;event[:,i]=b;balance[:,i]=S
    old=y['true']==o['win']
    if hard:
        margin=o['pmax']-o['pc']
        promote=copy>(1.-copy)*margin
        pred=np.where(promote,o['cand'],o['win'])
        won=pred==y['true']
    else:
        won=np.where(copy==0,old,(copy>=y['lo_true'])&(copy<=y['hi_true']))
    choose_event=event*best_event>(1-event)*(o['pmax']-subset)
    won=np.where(choose_event,where==y['true'],won)
    lg=np.log1p(copy*ratio_copy+event*ratio_event)
    prefix=-np.cumsum(lg,1)
    elapsed=np.cumsum(valid,1)
    positive=np.maximum(0.,lg)*(event>0)
    ignored=0. if p.earn else np.cumsum(positive,1)
    err=np.max(np.abs(prefix+balance+ignored-p.delta*elapsed))
    assert err<1.e-8 and np.max(prefix-elapsed*p.delta)<1.e-8
    idx=(np.arange(n),data['length']-1)
    previous=balance[np.arange(n),np.maximum(0,data['length']-2)]+p.delta
    pre=valid.copy();pre[idx]=False
    out=dict(doc=data['doc'],final=won[idx],base=old[idx],path_cost=prefix[idx]/data['length'],
        path_accuracy=(valid*won).sum(1)/data['length'],final_cost=-lg[idx],
        max_cost=(prefix/elapsed).max(1),worst=-lg.min(1),final_alpha=copy[idx],
        earned=(positive*pre).sum(1),event_total=(lg*(event>0)*pre).sum(1),
        events=((event>0)&pre).sum(1),before=previous,affordable=previous>=price[idx],
        winning=(o['cand']==y['true'])[idx],paid=(event+copy).sum(1)/data['length'],
        eligible=allowed[idx],activated=copy[idx]>0,ever=(positive*pre).max(1)>0)
    if trace:
        out.update(prefix=prefix,copy=copy,event=event,correct=won&valid,base_correct=old&valid)
        if hard:out['pred']=np.where(choose_event,where,pred)
    return out

def report(q,p):
    return {**asdict(p),**{k:float(v.mean()) for k,v in q.items() if k!='doc' and v.ndim==1},
        'maximal':float(q['max_cost'].max())}

def theoretical_check():
    rng=np.random.default_rng(34910)
    p=rng.dirichlet(np.ones(47),size=4096)
    mask=rng.random(p.shape)<.35
    mask[:,0]=True;mask[:,1]=False
    e=(p*mask).sum(1)
    A=rng.uniform(.0001,2.,len(p))
    B=np.log(2.)
    w=-np.expm1(-A)
    attainable=event_cost(A,e,B)<=w
    assert np.array_equal(attainable,A>=np.log1p(e))
    q=p*mask/e[:,None]
    for spend in (w,np.minimum(w,event_cost(A,e,B))):
        r=(1-spend[:,None])*p+spend[:,None]*q
        assert np.allclose(r.sum(1),1.,atol=1.e-12)
        S=A[:,None]+np.log(r/p)
        assert S.min()>-1.e-10
        value=np.where(mask,S,np.inf).min(1)
        assert (value[attainable]>B-1.e-10).all() and (value[~attainable]<B).all()
        ceiling=np.log1p(np.expm1(A)/e)
        if np.array_equal(spend,w):assert np.max(np.abs(value-ceiling))<1.e-10
    print('event bound dense check passed',len(p),flush=True)

def grid(arm='direct'):
    for cohort in ('title','other','unread','reserved'):
        for law in ('conditional','uniform'):
            for mode,goal in [('fraction',.25),('fraction',.75),('target',.30),('target',math.log(2.)),
                              ('strict',math.log(2.)),('bayes',.20)]:
                for trigger in (.005,.05):
                    for feat,cut in [('name',.08),('name',.02),('signal',.02)]:
                        yield Event(arm=arm,cohort=cohort,law=law,budget=mode,goal=goal,
                            trigger=trigger,signal=feat,cut=cut)

def joint_grid():
    # Equal lexical information, extra tuning freedom, but no access to the balance
    # in the specialist. The wrapper is an ordinary one-way Bayesian switch.
    for cohort in ('title','other','unread','reserved'):
        for law in ('conditional','uniform'):
            for goal in (.02,.20,1.):
                for trigger in (.005,.05):
                    for feat,cut in [('name',.08),('name',.02),('signal',.02),('signal',.08)]:
                        for action in ('soft','hard','bayes','hardbayes'):
                            yield Event(cohort=cohort,law=law,budget='bayes',goal=goal,
                                        trigger=trigger,signal=feat,cut=cut,action=action,fair_route=False)

def best(rows):
    return min(rows,key=lambda r:(-r['final'],r['path_cost']))

def parse(row):
    return Event(**{k:row[k] for k in Event.__dataclass_fields__})

def names(net):
    return {k:v.numpy() for k,v in net[0].groups.items()}

def pilot():
    theoretical_check()
    net=restored(21713,('direct','largeDirect','short-direct'))
    groups=names(net)
    preflight(net)
    dev=replay(net,'dev-alias',True)
    clean=replay(net,'dev-clean')
    bg=replay(net,'guard_dev')
    rows=[]
    for rule in grid():
        result=run_event(dev,groups,rule)
        rows.append(report(result,rule))
    write_csv(REPLAY/'event-grid.csv',rows)
    alternatives=[]
    for policy in joint_grid():
        alternatives.append(report(run_event(dev,groups,policy),policy))
    write_csv(REPLAY/'event-joint.csv',alternatives)
    for kind in ('soft','hard','bayes','hardbayes'):
        high=best([r for r in alternatives if r['action']==kind])
        print('joint-best',kind,parse(high),round(high['final'],4),round(high['path_cost'],4),flush=True)
    for cohort in ('title','other','unread','reserved'):
        for law in ('conditional','uniform'):
            high=best([r for r in rows if r['cohort']==cohort and r['law']==law])
            print('best',cohort,law,parse(high),*[round(high[k],4) for k in
                ('final','event_total','earned','path_cost','affordable')],flush=True)
    star=parse(best(rows))
    options=[
        ('main',star),('uniform',replace(star,law='uniform')),('relative',replace(star,law='conditional')),
        ('none',replace(star,budget='none')),('no_gain',replace(star,earn=False))]
    if 'placebo'+star.cohort in groups:
        options.append(('random',replace(star,cohort='placebo'+star.cohort)))
    for kind in ('hard','soft','bayes','hardbayes','clip','hardclip'):
        options.append((kind,replace(star,action=kind)))
        options.append(('open-'+kind,replace(star,action=kind,fair_route=False)))
    detailed=[]
    for arm in ('direct','largeDirect','short-direct'):
        for name,cfg in options:
            p=replace(cfg,arm=arm)
            rec=report(run_event(dev,groups,p),p)
            rec.update(name=name,old=run_event(clean,groups,p)['final'].mean())
            guard=run_event(bg,groups,p)
            rec.update(guard=guard['path_cost'].mean(),max_guard=guard['max_cost'].max())
            detailed.append(rec)
            print(name,arm,*[round(rec[k],5) for k in ('final','old','guard','max_guard','affordable')],flush=True)
    write_csv(REPLAY/'event-pilot.csv',detailed)

if __name__=='__main__':pilot()
