"""Per-head convex bounds on a SiLU gate at one fixed pre-attention state."""
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import struct
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import numpy as np
from check_ba_local import HERE,SOURCE,FILES,INTERVALS

CACHE=HERE.parent/"cache/native"
CK=CACHE/"LoopLM-Llama3Arch-2x10-Muon"/"model.safetensors"
SHA="17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0"


def weights(extra=False):
    """Only about 6MB of BF16 weights enter the calculation."""
    with CK.open("rb") as f:
        digest=hashlib.sha256()
        while x:=f.read(4<<20):
            digest.update(x)
        assert digest.hexdigest()==SHA
        f.seek(0)
        n=struct.unpack("<Q",f.read(8))[0]
        doc=json.loads(f.read(n))
        def get(name,row=None):
            field=doc["model.layers.layers.0."+name+".weight"]
            assert field["dtype"]=="BF16"
            lo,hi=field["data_offsets"];shape=tuple(field["shape"])
            assert hi-lo==2*np.prod(shape)
            if row is not None:
                assert 0<=row<shape[0]
                shape=shape[1:]
                lo+=int(row*2*np.prod(shape));hi=lo+int(2*np.prod(shape))
            f.seek(8+n+lo)
            bf=np.frombuffer(f.read(hi-lo),dtype="<u2").reshape(shape)
            return (bf.astype("<u4")<<16).view("<f4").astype("d")
        gain=get("post_attention_layernorm")
        w=get("mlp.gate_proj",3051)*gain
        inp=get("input_layernorm")
        V=get("self_attn.v_proj").reshape(3,128,1536)
        O=get("self_attn.o_proj").reshape(1536,12,128)
        if extra:
            channel=np.zeros_like(w)
            channel[762]=gain[762]
            return w,inp,V,O,channel
        return w,inp,V,O


def features(w,inp,V,O):
    # O[d,head,dh], V[group,dh,d], w[d], inp[d].
    d,a,r=O.shape
    m=a//V.shape[0]
    assert V.shape==(a//m,r,d) and len(w)==len(inp)==d
    projected=(w@O.reshape(d,-1)).reshape(a,r)
    pull=np.stack([projected[k]@V[k//m] for k in range(a)])
    return pull*inp[None]


def numerators(h,w,feat):
    norm=np.sqrt(np.mean(h*h,-1,keepdims=True)+1.e-5)
    C=h@w
    scores=(h@feat.T)/norm
    n=h.shape[-2]
    donor=scores.sum(-1)
    lo=C+np.minimum.accumulate(scores,axis=-2).sum(-1)
    hi=C+np.maximum.accumulate(scores,axis=-2).sum(-1)
    out=dict(lo=lo,hi=hi,common_lo=C+np.minimum.accumulate(donor,axis=-1),
             common_hi=C+np.maximum.accumulate(donor,axis=-1),
             global_lo=C+scores.min(-2).sum(-1)[...,None],global_hi=C+scores.max(-2).sum(-1)[...,None],
             no_attn=C,self_attn=C+donor,to_first=C+donor[...,:1],
             uniform=C+donor.cumsum(-1)/np.arange(1,n+1))
    tol=1.e-7
    assert (out["global_lo"]<=lo+tol).all() and (hi<=out["global_hi"]+tol).all()
    assert (lo<=out["common_lo"]+tol).all() and (out["common_hi"]<=hi+tol).all()
    for name in ("self_attn","to_first","uniform"):
        assert (out["common_lo"]<=out[name]+tol).all() and (out[name]<=out["common_hi"]+tol).all()
    return out


def exhaustive():
    count=0;worst=0.
    rng=np.random.default_rng(998217)
    for _ in range(24):
        d,a,r,n=7,4,3,4
        w,inp,V,O,h=[rng.normal(size=s) for s in ((d,),(d,),(2,r,d),(d,a,r),(n,d))]
        limits=numerators(h,w,features(w,inp,V,O))
        # Direct equation, all choices for each independent head and all shared choices.
        vals=(h/np.sqrt((h*h).mean(-1,keepdims=True)+1.e-5)*inp)@V.reshape(2*r,d).T
        vals=vals.reshape(n,2,r)
        for i in range(n):
            sel=np.asarray(list(product(range(i+1),repeat=a)),int)
            same=(sel==sel[:,:1]).all(-1)
            picked=vals[sel,np.arange(a)//2].reshape(-1,a*r)
            oracle=(h[i]+picked@O.reshape(d,a*r).T)@w
            for key,expected in [("lo",oracle.min()),("hi",oracle.max()),("common_lo",oracle[same].min()),
                                 ("common_hi",oracle[same].max()),("self_attn",oracle[-1]),
                                 ("to_first",oracle[0]),("uniform",oracle[same].mean())]:
                err=abs(expected-limits[key][i])
                worst=max(err,worst)
                assert err<1.e-10
            count+=len(oracle)
    print("deterministic attention choices",count,"largest absolute discrepancy",worst)


def evaluate(name,w,proj,limits,diagnostics):
    f=CACHE/("path-llama-"+name+"-2-128-10-0.npy")
    with np.load(SOURCE/(name+".npz"),allow_pickle=False) as doc:
        actual=doc["gate"].astype("d")
    a=np.load(f,mmap_mode="r")
    assert a.shape==(12,2,128,len(w))
    records=[]
    for step in range(10):
        h=a[step].astype("d")
        q=numerators(h,w,proj)
        q["actual"]=actual[step]
        q["cos_zero"]=(h[:,0:1,:]*h).sum(-1)/np.linalg.norm(h[:,0:1,:],axis=-1)/np.linalg.norm(h,axis=-1)
        q["rms"]=np.mean(h*h,-1)**.5
        records.append(q)
    fields={key:np.stack([item[key] for item in records]) for key in records[0]}
    np.testing.assert_array_equal(fields["self_attn"][:,:,0]>0,actual[:,:,0]>0)
    assert (fields["lo"]>1.e-7).sum()==((fields["lo"]>1.e-7)&(actual>0)).sum()
    assert (fields["hi"]< -1.e-7).sum()==((fields["hi"]< -1.e-7)&(actual<0)).sum()
    C=fields["no_attn"]
    for key,B in limits.items():
        fields[key+"_ratio"]=C/B
    for step in range(10):
        for row in range(2):
            candidates=[0]
            if name=="noise" and row==1:candidates.extend([1,2,18])
            if name=="train" and row==0:candidates.append(84)
            for i in candidates:
                diagnostics.append(dict(data=name,step=step+1,row=row,index=i,
                                   **{key:vals[step,row,i] for key,vals in fields.items()}))
    for begin,end in INTERVALS:
        for location,cols in (("first",slice(1)),("others",slice(1,None))):
            obs={key:x[begin-1:end,:,cols].reshape(-1) for key,x in fields.items()}
            y=obs["actual"]>0
            rec=dict(data=name,start=begin,end=end,group=location,count=len(y),positive=int(y.sum()))
            for k in ("","common_","global_"):
                fixed=(obs[k+"lo"]>0)|(obs[k+"hi"]<0)
                stem=k+"cert"
                rec[stem]=int(fixed.sum())
                rec[stem+"_ratio"]=float(fixed.mean())
                rec[stem+"_positive"]=int((fixed&y).sum())
            for key in ("no_attn","self_attn","to_first","uniform"):
                alternate=obs[key]>0
                rec[key+"_diff"]=int((alternate!=y).sum())
                rec[key+"_positive"]=int(alternate.sum())
            for key in limits:
                ratio=obs[key+"_ratio"]
                rec[key+"_count"]=int((abs(ratio)>1).sum())
                rec[key+"_min"]=float(abs(ratio).min())
                rec[key+"_max"]=float(abs(ratio).max())
            yield rec


def write(tag,entries):
    with (HERE/(tag+".csv")).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(entries[0]))
        writer.writeheader()
        writer.writerows(entries)


if __name__=="__main__":
    exhaustive()
    w,inp,V,O=weights()
    P=features(w,inp,V,O)
    limits=dict(any_source=np.sqrt(len(w))*np.linalg.norm(P,axis=1).sum(),
                any_common=np.sqrt(len(w))*np.linalg.norm(P.sum(0)))
    print("B",limits)
    diag=[]
    entries=[q for name in FILES for q in evaluate(name,w,P,limits,diag)]
    write("ba-box",entries);write("ba-box-outliers",diag)
    for r in entries:
        if r["start"]==r["end"]:continue
        print(*(r[k] for k in ("data","group","start","end","count","cert","common_cert","global_cert",
                               "any_source_count","any_common_count","no_attn_diff","self_attn_diff",
                               "to_first_diff","uniform_diff")),round(r["any_source_min"],4),round(r["any_source_max"],4))
