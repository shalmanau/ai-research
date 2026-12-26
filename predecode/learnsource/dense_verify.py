"""Recompute actual 4096-way probabilities, independently of threshold-only scoring."""
from phrase_confirm import *
from event_confirm import recipe
from phrase_math import schedule

@t.inference_mode()
def events(seed):
    net=restored(seed,('direct',))
    c,pp,d=net
    regs=recipe(restored(seed,ALL_ARMS+('short-direct',)))
    data=cases('fresh-alias',seed)
    full=0;worst=0.
    for start in range(0,32,4):
        b=tensorize(take(data,slice(start,start+4)))
        x=b['x']
        y=t.cat([x[:,1:],t.zeros_like(x[:,:1])],1)
        y.scatter_(1,(b['len']-1)[:,None],b['label'][:,None])
        obs,per=extract_batch(c,pp,d,x,y,True)
        replay_data=concatenate([dict(doc=b['doc'],length=b['len'],shared=obs,arms=per)])
        idx=t.arange(T)[None].expand_as(x)
        k,h,z,p=frozen(c,x,idx,precise=True)
        weights=pp['direct'](k,h,z,idx)[0][:,:,:-1].double()
        weights/=weights.sum(2,keepdim=True)
        distribution=t.zeros_like(p).scatter_add_(2,x[:,None].expand(-1,T,-1),weights)
        valid=idx<b['len'][:,None]
        for tag in ('main-003','soft-tuned-003','hard-tuned-003','uniform-best-003','random-003'):
            plan=regs[tag]
            outcome=run_event(replay_data,names(net),plan,True)
            copy=t.from_numpy(outcome['copy'])[:,:,None]
            expand=t.from_numpy(outcome['event'])[:,:,None]
            event=c.groups[plan.cohort]
            gate=1.-copy-expand
            r=p*gate
            if plan.action in ('soft','bayes','clip'):r+=distribution*copy
            else:
                cand=distribution.argmax(2,keepdim=True)
                r.scatter_add_(2,cand,copy)
            if plan.law=='conditional':r[:,:,event]+=expand*p[:,:,event]/p[:,:,event].sum(2,keepdim=True)
            else:r[:,:,event]+=expand/len(event)
            assert (r.sum(2)-1).abs().max()<1.e-10
            assert t.equal((r.argmax(2)==y)&valid,t.from_numpy(outcome['correct']))
            ratio=(r/p).gather(2,y[:,:,None]).squeeze(2)
            price=-t.cumsum(ratio.log()*valid,1)
            err=(price-t.from_numpy(outcome['prefix'])).abs().max().item()
            assert err<1.e-8
            historic=F.pad(price[:,:-1],(1,0))
            floor=t.exp(historic-(idx.double()+1.)*plan.delta)
            assert ((r/p).amin(2)[valid]>=floor[valid]-1.e-9).all()
            full+=int(valid.sum());worst=max(worst,err)
    return dict(seed=seed,event_steps=full,price_error=worst)

@t.inference_mode()
def words(seed,part):
    c=Core(seed)
    plan=declared()['main']
    source=load_phrases(part)
    rows=collected(part,seed)
    n=0;count=0;stale=0;drift=0.
    for case,row in zip(source,rows):
        assert case['doc']==row['doc']
        word,branch=proposal(row,plan.source)
        if not word:continue
        S,_=budget(row,plan)
        costs=schedule(branch['path'],S+plan.delta,plan.delta,plan.policy)
        if costs is None:continue
        proposal_ids=word+[branch['boundary']]
        prefix=case['x']
        data=t.tensor([prefix+word])
        idx=t.arange(len(prefix)-1,len(prefix)+len(word))[None,:]
        p=frozen(c,data,idx,precise=True)[3][0]
        # A true deployment computes its schedule with the logits of that very pass.
        current=path_row(p,word)
        assert current['boundary']==branch['boundary']
        stored=costs
        costs=schedule(current['path'],S+plan.delta,plan.delta,plan.policy)
        assert costs is not None
        for i,(wanted,charge) in enumerate(zip(proposal_ids,costs)):
            A=S+plan.delta
            r=math.exp(-charge)*p[i]
            r[wanted]+=-math.expm1(-charge)
            assert abs(float(r.sum())-1.)<1.e-10
            # Rebatching can introduce FP32 kernel differences larger than the rank epsilon.
            expected=branch['path'][i]
            assert abs(float(p[i,wanted])-expected[0])<1.e-4
            assert abs(float(p[i].max())-expected[1])<1.e-4
            drift=max(drift,abs(float(p[i].max())-expected[1]))
            # Count failures if the old costs were inappropriately reused with new logits.
            old=math.exp(-stored[i])*p[i]
            old[wanted]+=-math.expm1(-stored[i])
            stale+=int(old.argmax()!=wanted)
            assert int(r.argmax())==wanted
            assert (r/p[i]).min()>=math.exp(-A)-1.e-8
            S=A+math.log(float(r[wanted]/p[i,wanted]));count+=1
        n+=1
        if n==64:break
    return dict(part=part,seed=seed,branches=n,steps=count,stale_cost_misses=stale,max_rebatch_drift=drift)

if __name__=='__main__':
    out=[]
    for seed in SEEDS:
        out.append(events(seed))
        for part in ('books','wikipedia'):out.append(words(seed,part))
        print(out[-3:],flush=True)
    write_json('dense-verification.json',out)
