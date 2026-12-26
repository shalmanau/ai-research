"""Independent provisional votes retained over time. Causal fixed grids with no future labels."""
from pathlib import Path
import numpy as np
from caucus.traces import Corpus, MATH, Votes
from caucus.rules import FIELDS,take,pick,cost,record,counts
from caucus.study import save,costs,hull,comparison
THRESH=np.array([0.,.75,.9,.95,.99,.995,.999,.9999,.99999,.999999,1.])
def assess(r,stride):
    times=np.r_[r.ds.grid[stride-1::stride],r.ds.end.max()]
    k=r.k;allr=np.arange(r.n)
    lasttime=np.zeros((r.n,k),int)
    b=cost(r)
    recs=[];hist=[];values={};winners={};y_by_step=[]
    def report(key,strength):
        # If several pairs pass a threshold simultaneously, strongest pair first,
        # equal scores broken by independent seed order.
        j=strength.argmax(1)
        values.setdefault(key,[]).append(take(strength,j))
        winners.setdefault(key,[]).append(j)
    for it,u in enumerate(times):
        v,y=r.lookup(u);at=np.minimum(u,r.ordered[:,-1]);valid=v.answer!=0
        J=np.argsort(np.minimum(r.end,u+1),kind='stable',axis=1)
        ranked,ry=r.sort(v,y,u)
        j=take(J,pick(ranked))
        b=b.add(v.subset(v.time>lasttime));lasttime=v.time
        recs.append(record(r,at,b,v,y,j))
        y_by_step.append(y)
        report('confidence',np.where(valid,v.conf,-1))
        report('ent',np.where(valid,np.exp(-v.entropy),-1))
        # Repeated high-confidence votes by *one* chain. A saved final is not a new vote.
        if hist:
            p=hist[-1]
            own=(p.answer==v.answer)&valid&(v.time!=p.time)
            report('repeat',np.where(own,np.minimum(p.conf,v.conf),-1))
        else:
            report('repeat',np.full((r.n,k),-1.))
        if k>=2:
            rivals=np.full((r.n,k),-1.0)
            eye=np.eye(k,dtype=bool)[None,:,:]
            # Each past vote is compared to today's candidate only on other streams.
            for age,p in enumerate([v]+hist[::-1]):
                support=(v.answer[:,:,None]==p.answer[:,None,:])&~eye&valid[:,:,None]
                best=np.where(support,p.conf[:,None,:],-1.).max(-1)
                rivals=np.maximum(rivals,best)
                if age in (0,1,3):
                    report('sync' if age==0 else f'memory{age+1}',np.minimum(v.conf,rivals))
            for age in (1,3):
                if len(hist)<age:report(f'memory{age+1}',np.minimum(v.conf,rivals))
            report('all',np.minimum(v.conf,rivals))
        hist.append(v)
    # No policy uses a candidate which is not read at the current timestep.
    meta=np.stack(recs);hits=np.stack(y_by_step)
    ix=r.rows[:,None];out={}
    default=meta[-1].copy()
    for method,s in values.items():
        score=np.stack(s)
        fire=score[:,:,None]>=THRESH
        anyfire=fire.any(0)
        step=fire.argmax(0)
        who=np.stack(winners[method])[step,ix]
        got=meta[step,ix].copy()
        got[:,:,0]=hits[step,ix,who]
        got[:,:,6]=0
        got[:,:,7]=1
        got[:,:,9]=got[:,:,0]*got[:,:,8]
        cross=np.zeros_like(step,dtype=bool)
        if method in ('all','memory2','memory4'):
            cross=anyfire&(np.stack(values['sync'])[step,ix]<THRESH)
        got=np.where(anyfire[:,:,None],got,default[:,None,:])
        got=np.concatenate([got,cross[:,:,None]],-1)
        block=got.reshape(r.ds.n,-1,len(THRESH),got.shape[-1]).mean(1)
        for t,arr in zip(THRESH,block.transpose(1,0,2)):
            out[f'b{k}.{stride}.{method}.{t}']=arr
    return out
def run(part):
    scores=[];tags=MATH if part!='transfer' else ('gpqa',)
    names=None
    for tag in tags:
        ds=Corpus(tag,part)
        pool={}
        for w in range(1,5):
            r=ds.batch(w)
            for s in (1,2,4):pool.update(assess(r,s))
            print(tag,w,len(pool),flush=True)
        if names is None:names=list(pool);ids=ds.ids
        assert names==list(pool) and ids==ds.ids
        scores.append(np.stack(list(pool.values())))
    target=Path(f'results/bv-{part}')
    np.savez_compressed(target,stats=np.stack(scores).astype('f'),tags=tags,qid=ids,split=ds.splits,methods=names,
                        fields=FIELDS+('async_only',))
    analyze(part)
def analyze(part):
    with np.load(f'results/bu-{part}.npz') as raw:
        old=raw['stats'].mean(2);oldnames=raw['methods'].tolist();ids=raw['qid']
    with np.load(f'results/bv-{part}.npz') as raw:
        x=raw['stats'].astype(float).mean(2);keys=raw['methods'].tolist();tags=raw['tags'].tolist()
        np.testing.assert_array_equal(raw['qid'],ids)
    base=np.array([m.split('.')[2] not in ('all','memory2','memory4') for m in keys])
    out=[]
    for i,tag in enumerate(tags+(['macro'] if len(tags)>1 else [])):
        raw=x[i] if tag!='macro' else x.mean(0)
        prev=old[i] if tag!='macro' else old.mean(0)
        h=hull(oldnames+list(np.array(keys)[base]),np.r_[costs(prev),costs(raw)[base]],np.r_[prev[:,0],raw[base,0]])
        trials=[]
        for j,k in enumerate(keys):
            if base[j]:continue
            row=raw[j];x0=costs(row);y=row[0]
            gain,p,q=comparison(h,x0,y)
            sync=raw[keys.index(k.replace(k.split('.')[2],'sync'))]
            record=dict(tag=tag,k=k,cost=x0,correct=y,gain=100*gain,dcost=1-x0/p if np.isfinite(p) else np.nan,
                        earlier_only=row[-1],vs_sync=100*(y-sync[0]),save_vs_sync=1-x0/costs(sync))
            out.append(record);trials.append(record)
        print(tag,max(trials,key=lambda t:t['gain']),flush=True)
        print('savings',max([t for t in trials if np.isfinite(t['dcost'])],key=lambda t:t['dcost']),flush=True)
    save('results/bv-'+part+'-devscreen.csv',out)
if __name__=='__main__':
    import sys
    if '--analyze' in sys.argv:analyze(sys.argv[1])
    else:run(sys.argv[1])
