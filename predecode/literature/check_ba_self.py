"""Measure whether a one-component edit directly depresses its own gate coordinate.

No rollout under edited weights. State inputs and values come from the original trajectory.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from check_ba_box import CK,HERE,CACHE,SOURCE,weights,write

ORIG=.49609375
LEVELS=(-24.,-20.,-16.,-12.,-10.,-8.,-6.,-4.,-2.,0.,ORIG,2.,4.,6.,8.,10.,12.,16.,20.,24.)
J=3051;C=762


def mem(key):
    with CK.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        doc=json.loads(f.read(n))
    if key!="model.embed_tokens":key="model.layers.layers.0."+key
    item=doc[key+".weight"]
    assert item["dtype"]=="BF16"
    return np.memmap(CK,dtype="<u2",mode="r",offset=8+n+int(item["data_offsets"][0]),shape=tuple(item["shape"]))


def decode(z):
    return (np.asarray(z,dtype="<u4")<<16).view("<f4").astype("d")


def geometry(w):
    gain=decode(mem("post_attention_layernorm"))
    gates=mem("mlp.gate_proj")
    cols=mem("mlp.down_proj")
    d=decode(cols[:,J])
    np.testing.assert_array_equal(w,decode(gates[J])*gain)
    norm=lambda z:np.linalg.norm(z,axis=-1)
    parts=[]
    for j in range(0,len(gates),128):
        r=slice(j,j+128)
        u=decode(cols[:,r].T)
        v=decode(gates[r])*gain[None]
        own=(u*v).sum(-1)
        fixed=u@w
        parts.append(np.stack([own,own/(norm(u)*norm(v)),fixed,fixed/(norm(u)*norm(w))],axis=1))
    result=np.concatenate(parts)
    assert result.shape==(5376,4)
    rows=[]
    for name,allvalues in zip(("own_dot","own_cos","fixed_dot","fixed_cos"),result.T):
        y=allvalues[J]
        rows.append(dict(metric=name,value=y,rank_abs=int((abs(allvalues)>abs(y)).sum()+1),
                         count=len(allvalues),median_abs=np.median(abs(allvalues)),
                         p99_abs=np.quantile(abs(allvalues),.99),largest_abs=abs(allvalues).max()))
        print(rows[-1],flush=True)
    write("ba-self-rank",rows)
    return d


def score():
    w,inp,V,O,chan=weights(extra=True)
    d=geometry(w)
    coupling=w@d
    cases=[];trajectories=[];all_keys=set()
    for name in ("train","validation","noise","blank"):
        state=np.load(CACHE/("path-llama-"+name+"-2-128-10-0.npy"),mmap_mode="r")
        h=state[:10,:,0].reshape(-1,len(w)).astype("d")
        norm=lambda x:np.sqrt((x*x).mean(-1,keepdims=True)+1.e-5)
        v=(h/norm(h)*inp)@V.reshape(384,-1).T
        heads=v.reshape(len(h),3,128).repeat(4,axis=1).reshape(len(h),1536)
        z=h+heads@O.reshape(1536,1536).T
        R=norm(z).reshape(10,2)
        M=(z@w).reshape(10,2)
        g=M/R
        x=(z@chan).reshape(10,2)/R
        sigmoid=np.exp(-np.logaddexp(0.,-g))
        with np.load(SOURCE/(name+".npz"),allow_pickle=False) as doc:
            np.testing.assert_allclose(g,doc["gate"][:,:,0],rtol=.0002,atol=.0002)
            np.testing.assert_allclose(x,doc["channel"][:,:,0],rtol=.0002,atol=.0002)
        slope=coupling*x*sigmoid*g
        delta=(-24.-ORIG)*slope
        ratio=(-24.-ORIG)*coupling*x*sigmoid/R
        np.testing.assert_allclose(delta,M*ratio,rtol=1.e-10,atol=1.e-10)
        for t in range(9):
            for j in range(2):
                change=M[t+1,j]-M[t,j]
                cases.append(dict(data=name,row=j,step=t+1,gate=g[t,j],channel=x[t,j],R=R[t,j],M=M[t,j],
                             M_after=M[t+1,j],normal_change=change,slope=slope[t,j],local=delta[t,j],
                             relative=ratio[t,j],drift_ratio=delta[t,j]/change))
        interval=slice(3,7)
        drift=delta[interval]/np.diff(M,axis=0)[interval]
        print(name,"all delta negative",bool((delta[interval]<0).all()),"median local/gate",
                float(np.median(ratio[interval])),"drift ratios",np.quantile(drift,[0,.5,1]),flush=True)
        if name=="blank":continue
        for row in range(2):all_keys.add(state[0,row,0].tobytes())
        cum=np.vstack([np.zeros((1,2)),np.cumsum(slope,0)[:-1]])
        for theta in LEVELS:
            pred=M+(theta-ORIG)*cum
            at=np.where((pred[3:]<=0).any(0),(pred[3:]<=0).argmax(0)+4,-1)
            for row in range(2):
                trajectories.append(dict(data=name,row=row,weight=theta,possible=int(pred[2,row]>0),
                                    gate=int(at[row]) if pred[2,row]>0 else -2))
    print("first embeddings in six natural/random traces",len(all_keys),flush=True)
    write("ba-self-local",cases)
    write("ba-self-predict",trajectories)


def compare():
    with (HERE/"ba-self-predict.csv").open("r",encoding="utf-8") as f:
        predictions=list(csv.DictReader(f))
    out=[]
    with np.load(HERE.parent/"reports/native/knob-depth/turns.npz",allow_pickle=False) as doc:
        table=doc["gate"]
        levels=doc["levels"].tolist()
        seen=decode(mem("model.embed_tokens")[doc["source"]]).astype("f")
    seen=set(row.tobytes() for row in seen)
    for name in ("train","validation","noise"):
        state=np.load(CACHE/("path-llama-"+name+"-2-128-10-0.npy"),mmap_mode="r")
        print(name,"overlap",sum(row.tobytes() in seen for row in state[0,:,0]))
    def curve(events):
        valid=events[events!=-2]
        return ((valid[:,None]>0)&(valid[:,None]<=np.arange(4,11))).mean(0)
    for theta in LEVELS:
        truth=table[levels.index(theta)]
        early=np.asarray([int(r["gate"]) for r in predictions if float(r["weight"])==theta])
        assert len(early)==6 and (truth!=-2).any() and (early!=-2).any()
        x,y=curve(early),curve(truth)
        median=lambda a:next((int(s+4) for s,v in enumerate(a) if v>=.5),None)
        cost=abs(x-y).sum();base=abs(y-np.array([0]*6+[1])).sum()
        out.append(dict(weight=theta,n=int((truth!=-2).sum()),available=int((early!=-2).sum()),
                        forecast_median=median(x),observed_median=median(y),cumulative_error=cost,null=base))
        print(theta,median(x),median(y),round(float(cost),4),round(float(base),4))
    write("ba-self-check",out)


if __name__=="__main__":
    if "--compare" in sys.argv:compare()
    else:score()
