"""Independent BH checks using the generated P histories (no logits or weights required)."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
HOME=Path(__file__).resolve().parent
TAGS=("test","news","storytest")
NAMES=("replay","raw9","raw8","raw7","lead8","lead7","calibrated","az8","feedback8")
CYCLES=(10,9,8,7,8,7,8,8,8)
SEED=461725


def save(name,rows):
    with (HOME/(name+".csv")).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def archive(root,tag,smoke=False):
    with np.load(Path(root)/(tag+".npz"),allow_pickle=False) as raw:
        assert tuple(raw["methods"])==NAMES
        ids=raw["ids"]
        stats=raw["stats"].astype("d")
        logp=raw["logp"]
        assert ids.shape==logp.shape==((1,2,3) if smoke else (48,5,32))
        assert stats.shape==(len(NAMES),)+ids.shape+(6,)
        assert np.isfinite(stats).all() and np.isfinite(logp).all() and ids.min()>=0 and ids.max()<128256
        assert np.all(stats[...,0]==stats[:1,...,0])
        assert abs(stats[0,...,0]-logp).max()<.003
        assert stats[...,2].min()>-.0002 and stats[...,3].min()>0 and stats[...,3].max()<1.001
        assert np.isin(stats[...,4:],[0.,1.]).all()
        assert (stats[0,:,0,:,5]==1.).mean()>.995
        assert abs(stats[0,...,2]).mean()<.0002
        # The first context is identical for all draws from a given prompt.
        assert np.ptp(stats[:,:,:,0,3],axis=2).max()<.003
    meta=json.loads((Path(root)/(tag+".json")).read_text())
    if not smoke:
        ref=json.loads((HOME.parent/"reports/native/generate/sources.json").read_text())
        assert ref[tag]==meta["source"]
        assert sum(b["batch"] for b in meta["run"])==48
    print(tag,"logp consistency",abs(stats[0,...,0]-logp).max(),"replay mismatch",abs(stats[0,...,1]-logp).max())
    # First trajectory is greedy, never part of a stochastic expectation.
    return stats[:,:,1:,:,1]-stats[:,:,1:,:,0],np.minimum(1.,stats[:,:,1:,:,3])


def before(x,first=1.):
    return np.concatenate([np.full_like(x[...,:1],first),x[...,:-1]],axis=-1)


def metrics(ell,overlap):
    z=np.cumsum(ell,axis=-1)
    oracle=np.exp(np.minimum(z,0.))
    block=np.minimum.accumulate(oracle,axis=-1)
    token=np.exp(np.cumsum(np.minimum(ell,0.),axis=-1))
    rb=before(token)*overlap
    assert (token<=block+1.e-10).all() and (block<=oracle+1.e-10).all()
    return token,block,oracle,rb


def upper(ell,overlap,c):
    assert .5<=c<=1.
    _,b,_,_=metrics(ell,overlap)
    prop=before(b)
    prior=overlap[...,0]
    rough=np.sum((prop*overlap)[...,1:],axis=-1)
    # x=exp(-ell)=P/Q. The first branch is only evaluated where 1-O >= 1-c.
    tv_def=-np.expm1(-np.maximum(ell,0.))
    omega=np.where((overlap<=c)&(overlap<1),tv_def/np.maximum(1.-overlap,1.e-12),overlap)
    refined=np.sum((prop*omega)[...,1:],axis=-1)
    return prior,rough,refined


def ceiling(prior,tail,c):
    # For κ>=1/2 the adaptive speed is bounded by the maximum of the two RHS terms.
    return np.maximum(.5/c,(1.+prior+tail)/(1.+c*(1.+tail)))


def tightened(prior,tail,c):
    # O <= c implies O <= κ only for speed >= 1. In all other cases cap from below by 1.
    return np.maximum(1.,ceiling(prior,tail,c))


def estimate(x,draw,q=.025):
    return (x.mean(),*np.quantile(draw@x,[q,1-q]))


def report(root):
    rng=np.random.default_rng(SEED)
    by_length=[];contrast=[];cost=[]
    for tag in TAGS:
        ell,overlap=archive(root,tag)
        draw=rng.multinomial(48,np.full(48,1./48),size=20000)/48
        token,block,oracle,rb=metrics(ell,overlap)
        eal=np.cumsum(block,axis=-1)
        for base in ["raw8","raw9","lead8","calibrated","feedback8"]:
            for name,m in [("accept16",block),("EAL16",eal)]:
                difference=(m[NAMES.index("az8")]-m[NAMES.index(base)])[...,15].mean(-1)
                q=.025/(6 if base=="raw8" else 1)
                est,l,u=estimate(difference,draw,q)
                contrast.append(dict(tag=tag,metric=name,alt="az8",base=base,
                                     difference=est,lo=l,hi=u,tail=q,
                                     positive_prompts=int((difference>0).sum())))
        for j,key in enumerate(NAMES):
            for h in range(32):
                get=lambda x:float(x[j,:,:,h].mean())
                by_length.append(dict(tag=tag,method=key,h=h+1,token=get(token),
                    block=get(block),oracle=get(oracle),rb_token=get(rb),
                    expected_token=get(np.cumsum(token,axis=-1)),
                    expected_block=get(eal),expected_oracle=get(np.cumsum(oracle,axis=-1))))
            for c in (.7,.8,.9):
                fixed=(1.+eal[j].mean((0,1)))/(1.+c*np.arange(1,33))
                prior,a,d=[x.mean(-1) for x in upper(ell[j],overlap[j],c)]
                record=dict(tag=tag,method=key,c=c,fixed_max=fixed.max(),fixed_h=1+int(np.argmax(fixed)),
                       fixed4=fixed[3],fixed8=fixed[7],fixed16=fixed[15],fixed32=fixed[31],
                       first=prior.mean(),rough_tail=a.mean(),refined_tail=d.mean())
                for name,tail in [("rough",a),("refined",d)]:
                    estimate_bound=ceiling if name=="rough" else tightened
                    record[name]=estimate_bound(prior.mean(),tail.mean(),c)
                    lo,hi=np.quantile(estimate_bound(draw@prior,draw@tail,c),[.025,.975])
                    record[name+"_lo"]=lo;record[name+"_hi"]=hi
                cost.append(record)
                if c==CYCLES[j]/10:
                    print(tag,key,"c",c,"H16 token/block/TV",*np.round([getm[j,:,:,15].mean() for getm in
                        [token,block,oracle]],4),"fixed h, max",record["fixed_h"],round(record["fixed_max"],4),
                        "upper",round(record["rough"],4),round(record["refined"],4))
    save("bh-lengths",by_length)
    save("bh-contrast",contrast)
    save("bh-cost",cost)
    print("primary",all(row["lo"]>0 for row in contrast if row["base"]=="raw8"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    if args.smoke:
        x,o=archive(args.root,"test",True)
        assert np.isfinite(np.stack(upper(x,o,.8))).all()
    else:
        report(args.root)
