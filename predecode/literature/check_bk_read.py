"""Explore decoding ordered names directly from 28-restricted readouts and two interventions.
No fitting, support labels or full vocabulary used in the estimator.
"""
from pathlib import Path
import numpy as np
from check_be import square,write,digest
import sys,json


def strict_high(x,i):
    a=x[np.arange(len(i)),i]
    return (x>=a[:,None]).sum(1)==1


def pairrank(x,j):
    """14 unsigned candidate pairs known. Direction determined by the sign."""
    scores=x[:,:14]-x[:,14:]
    return strict_high(abs(scores),j%14)


def assess(z,j):
    assert z.ndim==4 and z.shape[1:]==(2,2,28)
    n=len(z)
    i=np.stack([j,j+14],1)
    g=i.ravel()
    h=(g+14)%28
    v=z.reshape(-1,2,28)
    s=(v[:,0]-v[:,1])/2.
    both=s.reshape(n,2,28)
    d=(both[:,0]-both[:,1])/2.
    pos=(v[:,0]+v[:,1])/2.
    r=pos.reshape(n,2,28)
    noquery=(r[:,0]-r[:,1])/2.
    noorder=(both[:,0]+both[:,1])/2.
    ordinary=strict_high(v[:,0],g)&strict_high(v[:,1],h)
    # Blind estimate of two names by presence, unordered. No tie at the second cutoff.
    def presence(x,a,b):
        weaker=np.minimum(x[np.arange(len(x)),a],x[np.arange(len(x)),b])
        return (x>=weaker[:,None]).sum(1)==2
    result=dict(both1=ordinary.reshape(n,2).mean(1),both2=ordinary.reshape(n,2).all(1),
           present1=presence(pos,g,h).reshape(n,2).mean(1),
           present2=presence(r.mean(1),j,j+14))
    for label,x,a,b in [("query",s,g,h),("both",d,j,j+14),("position",noquery,j,j+14),("identity",noorder,j,j+14)]:
        first=strict_high(x,a)
        second=strict_high(-x,b)
        yes=first&second
        rev=strict_high(-x,a)&strict_high(x,b)
        gap=x[np.arange(len(x)),a]-x[np.arange(len(x)),b]
        alt=pairrank(x,a)
        fields=dict(first=first,second=second,both=yes,reverse=rev,member=gap>0,
                    gap=gap,restricted=alt&(gap>0),identified_pair=alt)
        for key,a0 in fields.items():
            result[label+"_"+key]=a0.reshape(n,-1).mean(1)
    return result


def control():
    rng=np.random.default_rng(692095)
    n=150
    j=rng.integers(0,14,n)
    sign=np.array([1.,-1.,-1.,1.]).reshape(1,2,2,1)
    d=np.eye(28)[j]-np.eye(28)[j+14]
    z=sign*d[:,None,None,:]
    only=assess(z,j)
    assert np.min(only["both_both"])==1 and np.min(only["query_both"])==1
    assert np.max(only["identity_both"])==0 and np.max(only["position_both"])==0
    assert np.max(assess(np.zeros_like(z),j)["both_both"])==0
    h=z+10*rng.normal(size=(n,1,2,28))+10*rng.normal(size=(n,2,1,28))
    result=assess(h,j)
    assert np.min(result["both_both"])==1 and result["query_both"].mean()<.1
    assert np.max(abs(result["both_gap"]-2.))<1.e-10
    swap=assess(h[:,::-1],j)
    assert np.min(swap["both_reverse"])==1
    print("synthetic 150 perfect, additive, reversed and ties passed")


def read(folder):
    raw=(folder/"bindings.json").read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests["rows"])
    saved=folder/"scored.npz"
    assert digest(saved.read_bytes())=="9dec57cfda2eb4eff375c2ee5e08a77c6e803f2c2b0ab98937f1a722e4f36e1e"
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc["stats"]
        labels=doc["methods"].tolist()
    rows=[]
    for mode in ("raw","unit","softmax"):
        outputs={}
        for a,label in enumerate(labels):
            z=scores[a,index][:,:,6:].astype("d").reshape(-1,2,2,28)
            if mode=="unit":
                z=(z-z.mean(-1,keepdims=True))/z.std(-1,keepdims=True)
            elif mode=="softmax":
                z=np.exp(z-np.logaddexp.reduce(z,axis=-1,keepdims=True))
            assert np.isfinite(z).all()
            outputs[label]=assess(z,groups[:,2])
        for label,out in outputs.items():
            for f in [-1,0,1,2,3]:
                use=np.ones(len(index),bool) if f<0 else groups[:,1]==f
                origins=outputs["raw@8"]["both_both"][use].astype(bool)
                now=out["both_both"][use].astype(bool)
                fields=dict(method=label,mode=mode,frame=f,n=int(use.sum()),
                            **{k:x[use].mean() for k,x in out.items()},
                            both_wins=int((now&~origins).sum()),both_losses=int((~now&origins).sum()))
                rows.append(fields)
            if label in ["raw@8","raw@9","raw@10","early@8","az@8","feedback@8"]:
                print(mode,label,"ordinary | presence | query rank28 | double rank28 | rank14 | pair sign | pos | role",
                   *[round(out[k].mean(),6) for k in ["both1","present2","query_both","both_both",
                                            "both_restricted","both_member","position_both","identity_both"]])
    write("bk-reading.csv",rows)


if __name__=="__main__":
    control()
    read(Path(sys.argv[1]))
