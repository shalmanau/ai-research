"""Exact top-1 error decomposition for BE, using a fixed hierarchy of candidate sets."""
import numpy as np
from pathlib import Path
import sys,json
from check_be import square,write,digest


def run(folder):
    raw=(folder/"bindings.json").read_bytes()
    assert digest(raw)=="78efba41a22bf125e775a61b0be4a6a3755ac9202cdb56f405f51fd042b2307d"
    guests=json.loads(raw)
    groups,index=square(guests["rows"])
    saved=folder/"scored.npz"
    assert digest(saved.read_bytes())=="9dec57cfda2eb4eff375c2ee5e08a77c6e803f2c2b0ab98937f1a722e4f36e1e"
    with np.load(saved,allow_pickle=False) as doc:
        scores=doc["stats"]
        labels=doc["methods"].tolist()
    ids=np.array([[guests["rows"][j]["idx"] for j in g] for g in index])
    goal=np.array([[guests["rows"][j]["goal"] for j in g] for g in index])
    def states(label):
        x=scores[labels.index(label),index]
        p=x[:,:,6:]
        target=np.take_along_axis(p,ids[...,None],-1)[...,0]
        foil=np.take_along_axis(p,((ids+14)%28)[...,None],-1)[...,0]
        pair=target>foil
        listed=(p>=target[...,None]).sum(-1)==1
        full=x[:,:,0]==goal
        assert np.all(pair>=listed) and np.all(listed>=full)
        return np.stack([pair,listed,full])
    rows=[]
    for label in labels:
        a,b=states("raw@8"),states(label)
        for size in (1,2,4):
            aa,bb=[v.reshape(3,len(groups),-1,size).all(-1) for v in [a,b]]
            for f in [-1,0,1,2,3]:
                use=np.ones(len(index),bool) if f<0 else groups[:,1]==f
                orig,edit=[v[:,use].reshape(3,-1) for v in [aa,bb]]
                before,after=[v.sum(0) for v in [orig,edit]]
                # States 0 wrong in pair, 1 right only in pair, 2 right in list, 3 right in full vocabulary.
                hist=np.bincount(before*4+after,minlength=16).reshape(4,4)
                net=np.array([hist[j,:].sum()-hist[:,j].sum() for j in [0,1,2]])
                corrected=hist[:3,3]
                lost=hist[3,:3]
                assert net.sum()==corrected.sum()-lost.sum()
                fields=dict(method=label,bundle=size,frame=f,n=hist.sum(),before=orig[2].sum(),after=edit[2].sum(),
                    wins=int(corrected.sum()),losses=int(lost.sum()),gain=int(net.sum()))
                for i,name in enumerate(["pair","list","full"]):
                    fields[name+"_before"]=orig[i].sum()
                    fields[name+"_after"]=edit[i].sum()
                    fields[name+"_wins"]=corrected[i]
                    fields[name+"_losses"]=lost[i]
                    fields[name+"_net"]=net[i]
                rows.append(fields)
                if label=="az@8" and f==-1:
                    print("bundle",size,"counts",hist.tolist(),"net",net.tolist(),"new",corrected.tolist(),"lost",lost.tolist())
    write("be-stages.csv",rows)


if __name__=="__main__":
    run(Path(sys.argv[1]))
