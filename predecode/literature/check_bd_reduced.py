"""Counterfactual first-state forecast from the previously frozen 4+4-neuron map.
Use --export once on local model files, then --predict without the original weights.
Use --compare when the independent full trajectories in reports/native/knob-depth exist.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from check_bd_early import LEVELS,BASE,HERE,DATA,write

ROOT=HERE.parent
OLD=ROOT/"reports/native/reduced/timer.json"
SOURCE=ROOT/"reports/native/wiring/decomp.npz"
PARAM=HERE/"bd-reduced-parameters.json"
OUTPUT=HERE/"bd-reduced-forecast.csv"
KEYS=((3051,1283,1436,3377),(4459,3523,497,4660))
VARIANTS=("third","none","sum","none_block0","sum_block0","third_block0")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def silu(x):
    return x*np.exp(-np.logaddexp(0.,-x))


def norm(x):
    return np.sqrt(np.mean(x*x,-1,keepdims=True)+1.e-5)


def export():
    from check_ba_box import CK,weights
    from check_ba_self import decode
    w,inp,V,O,chan=weights(extra=True)
    with CK.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        doc=json.loads(f.read(n))
    def mem(j,k):
        item=doc[f"model.layers.layers.{j}."+k+".weight"]
        assert item["dtype"]=="BF16"
        return np.memmap(CK,dtype="<u2",mode="r",offset=8+n+int(item["data_offsets"][0]),shape=tuple(item["shape"]))
    with np.load(SOURCE,allow_pickle=False) as doc0:
        mean=doc0["mean"].astype("d")
    D=[];G=[];U=[]
    for j,key in enumerate(KEYS):
        gain=decode(mem(j,"post_attention_layernorm"))
        D.append(decode(mem(j,"mlp.down_proj")[:,list(key)]))
        G.append(decode(mem(j,"mlp.gate_proj")[list(key)])*gain)
        U.append(decode(mem(j,"mlp.up_proj")[list(key)])*gain)
    D=np.concatenate(D,axis=1)
    G=np.concatenate(G);U=np.concatenate(U)
    B=np.column_stack([mean[3],D])
    old=read(OLD)
    np.testing.assert_array_equal(w,G[0])
    for key,actual in (("gram",B.T@B),("gate",G@B),("up",U@B)):
        np.testing.assert_allclose(actual,old[key],atol=1.e-7,rtol=1.e-10)
    h=mean[:3]
    v=(h/norm(h)*inp)@V.reshape(384,-1).T
    heads=v.reshape(3,3,128).repeat(4,axis=1).reshape(3,1536)
    z=h+heads@O.reshape(1536,1536).T
    u=z/norm(z)
    slopes=(u@chan)*silu(u@w)
    params=dict(base=BASE,keys=KEYS,index=762,response=(chan@B).tolist(),initial=slopes.tolist(),
                source_sha=digest(SOURCE),map_sha=digest(OLD))
    # Direct implementation of the same restricted FFN in 1536 coordinates.
    worst=0.;peak=0.
    for theta in LEVELS:
        d=theta-BASE
        up=U.copy();up[0]+=d*chan
        for mode in VARIANTS:
            x,a,moments=trajectory(old,params,theta,mode)
            y=mean[3]+d*start(slopes,mode)*D[:,0]
            direct=[y]
            for _ in range(15):
                for block in (0,1):
                    if block==1 and mode.endswith("_block0"):continue
                    p=slice(block*4,block*4+4)
                    act=y/norm(y)
                    y=y+D[:,p]@(silu(G[p]@act)*(up[p]@act))
                direct.append(y)
            full=np.stack(direct)
            err=np.linalg.norm(full-x@B.T,axis=-1)/np.linalg.norm(full,axis=-1)
            worst=max(worst,err.max())
            peak=max(peak,err[:6].max())
    print("basis verified","s3 and prior slopes",slopes,"max rel at 3-8",peak,"max rel at 3-18",worst)
    assert peak<1.e-6 and np.isfinite(worst)
    PARAM.write_text(json.dumps(params,indent=2)+"\n",encoding="utf-8")


def start(slopes,mode):
    return dict(third=slopes[2],sum=float(sum(slopes)),none=0.)[mode.split("_")[0]]


def trajectory(old,params,theta,mode):
    assert old["width"]==[4,4] and old["D"]==1536 and old["epsilon"]==1.e-5
    R,G,U=[np.array(old[k],dtype="d") for k in ("gram","gate","up")]
    delta=float(theta)-params["base"]
    U[0]+=delta*np.asarray(params["response"])
    u=np.zeros(len(R));u[0]=1.;u[1]=delta*start(params["initial"],mode)
    states=[u.copy()];gates=[]
    for _ in range(15):
        for j in (0,1):
            if j==1 and mode.endswith("_block0"):continue
            p=slice(j*4,j*4+4)
            radius=np.sqrt((u@R@u)/old["D"]+old["epsilon"])
            x=u/radius
            g=G[p]@x
            if j==0:gates.append(g[0])
            u[1+j*4:5+j*4]+=silu(g)*(U[p]@x)
        states.append(u.copy())
    x=np.stack(states)
    mag=np.sqrt(((x@R)*x).sum(1))
    angles=((x[1:]@R)*x[:-1]).sum(1)/mag[1:]/mag[:-1]
    gt=np.asarray(gates)
    def hit(b):
        ix=np.flatnonzero(b)
        return int(ix[0])+4 if len(ix) else -1
    return x,angles,dict(gate=hit(gt<=0),angle45=hit(angles<=np.sqrt(.5)))


def predict():
    old,params=read(OLD),read(PARAM)
    assert digest(OLD)==params["map_sha"]
    rows=[]
    for theta in LEVELS:
        for mode in VARIANTS:
            _,_,events=trajectory(old,params,theta,mode)
            rows.append(dict(mode=mode,weight=theta,**events))
    write(OUTPUT,rows)
    print("forecast rows",len(rows),"SHA",digest(OUTPUT))


def compare():
    with OUTPUT.open("r",encoding="utf-8") as f:raw=list(csv.DictReader(f))
    lookup={(float(r["weight"]),r["mode"]):r for r in raw}
    assert len(lookup)==len(LEVELS)*len(VARIANTS)
    with np.load(DATA,allow_pickle=False) as doc:
        assert doc["levels"].tolist()==list(LEVELS)
        truth={event:doc[event].astype(int) for event in ("gate","angle45")}
    h=np.arange(4,19)
    rows=[];summary=[]
    for event,data in truth.items():
        default=10 if event=="gate" else 9
        for i,theta in enumerate(LEVELS):
            sample=data[i,data[i]!=-2]
            assert len(sample)
            actual=(sample[:,None]>0)&(sample[:,None]<=h)
            median=next((int(step) for step,hit in zip(h,actual.mean(0)) if hit>=.5),-1)
            for mode in (*VARIANTS,"constant"):
                pred=int(lookup[theta,mode][event]) if mode!="constant" else default
                loss=((actual!=((pred>0)&(pred<=h))).sum(1))
                rows.append(dict(event=event,mode=mode,weight=theta,forecast=pred,observed_median=median,
                                 n=len(sample),right=int((sample<0).sum()),loss=float(loss.mean()),
                                 near=float((loss<=1).mean()),same=int(pred==median)))
        for label,check in [("positive",lambda x:2<=x<=24),("negative",lambda x:-24<=x<=-2),
                            ("center",lambda x:abs(x)<=24),("exterior",lambda x:abs(x)>24)]:
            for mode in (*VARIANTS,"constant"):
                selected=[r for r in rows if r["event"]==event and r["mode"]==mode and check(r["weight"])]
                result=dict(group=label,event=event,method=mode,n=len(selected),
                            **{k:float(np.mean([r[k] for r in selected])) for k in ("loss","near","same")})
                summary.append(result)
                if label in ("positive","negative"):print(label,event,mode,
                                      *[round(result[k],4) for k in ("loss","near","same")])
    write(HERE/"bd-reduced-detail.csv",rows)
    write(HERE/"bd-reduced-summary.csv",summary)
    focus={(r["event"],r["method"]):r["loss"] for r in summary if r["group"]=="positive"}
    print("primary",all(focus[e,"third"]<min(1.,focus[e,"constant"]) for e in truth))


if __name__=="__main__":
    if "--export" in sys.argv:export()
    if "--predict" in sys.argv:predict()
    if "--compare" in sys.argv:compare()
