"""Independent transfer check of the local FFN update ratio in a frozen two-block model.

From the project directory, after fetching the normal public caches:
    python literature/check_ba_data.py
    python literature/check_ba_transfer.py --test
    python literature/check_ba_transfer.py --run
    python literature/check_ba_transfer.py --summary

No logits are computed. Previous states are recalculated separately after changing one weight.
"""
import csv
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import numpy as np
from check_ba_box import weights,CK,CACHE,HERE,write
from check_ba_interval import TARGET,pulls,verdict,point,root,normalized,dot,mul,add,rms_sq,up,dn,constants

BEGIN=time.monotonic()
DOMAINS=("books","news","ru","noise")
VALUES={"native":.49609375,"minus24":-24.}
TAG=HERE/"ba-transfer-rows.csv"
BS=4


def elapsed():
    return round(time.monotonic()-BEGIN,2)


def sigmoid_lower(g):
    """exp(-g) <= (1+g/2**24)**(-2**24) for g > -2**24."""
    assert np.isfinite(g).all() and (g> -500).all() and (g<500).all()
    base=dn(1.+np.ldexp(g,-24))
    power=up(1./base)
    for _ in range(24):
        power=up(power*power)
    return dn(1./up(1.+power))


def reference(h,w,inp,V,O,c):
    y=mul(normalized(point(h)),point(inp))
    values=dot(y,point(V.reshape(384,1536).T))
    heads=tuple(np.repeat(x.reshape(len(h),3,128),4,axis=1).reshape(len(h),1536) for x in values)
    projected=dot(heads,point(O.reshape(1536,1536).T))
    z=add(point(h),projected)
    r2=rms_sq(z)
    gate_and_channel=dot(z,point(np.stack((w,c),axis=1)))
    gl=gate_and_channel[0][:,0];gu=gate_and_channel[1][:,0]
    al=np.maximum(0.,np.maximum(gl,-gu))
    bl=np.maximum(0.,np.maximum(gate_and_channel[0][:,1],-gate_and_channel[1][:,1]))
    gate_lower=dn(gl/np.where(gl<0,root(r2)[0],root(r2)[1]))
    upper_kappa,_=constants()
    flo=np.maximum(0.,dn(dn(dn(al*bl)/r2[1])*sigmoid_lower(gate_lower)))
    price=np.maximum(0.,dn(flo/up(TARGET*upper_kappa)))
    assert np.isfinite(price).all()
    return price,flo


def unit():
    from decimal import Decimal,localcontext
    rng=np.random.default_rng(998532)
    q=np.concatenate([np.linspace(-210.,230.,153),rng.uniform(-1.,1.,154)])
    result=sigmoid_lower(q)
    with localcontext() as ctx:
        ctx.prec=100
        for g,l in zip(q,result):
            exact=1/(1+Decimal.from_float(-g).exp())
            ratio=Decimal.from_float(l)/exact
            assert Decimal(".998")<ratio<=1,(g,l,exact)
    print("verified sigmoid intervals",len(q))


def implementation(samples):
    """Load only two physical blocks and requested embedding rows in FP32."""
    import torch as t
    import torch.nn.functional as F
    from safetensors import safe_open
    t.set_num_threads(1)
    try:t.set_num_interop_threads(1)
    except RuntimeError:pass
    t.set_float32_matmul_precision("highest")
    sys.path.insert(0,str(HERE.parent/"native"))
    from stories import att,phases
    cfgfile=CK.parent/"config.json"
    assert hashlib.sha256(cfgfile.read_bytes()).hexdigest()=="2c7ec16e010797ec48f877eb8401a06579d7810954f6c5dcd0624b1471073f66"
    cfg=json.loads(cfgfile.read_text())
    assert cfg["rms_norm_eps"]==1.e-5 and cfg["hidden_size"]==1536 and cfg["head_dim"]==128
    cs,sn=phases(128,cfg["rope_theta"],2048,"cpu",cfg["rope_scaling"])
    with safe_open(str(CK),framework="pt",device="cpu") as src:
        blocks=[]
        for layer in (0,1):
            prefix=f"model.layers.layers.{layer}."
            def weight(name):
                return src.get_tensor(prefix+name+".weight").float()
            blocks.append([weight(x) for x in ("input_layernorm","self_attn.q_proj","self_attn.k_proj",
                "self_attn.v_proj","self_attn.o_proj","post_attention_layernorm",
                "mlp.gate_proj","mlp.up_proj","mlp.down_proj")])
        table=src.get_tensor("model.embed_tokens.weight")
        embeds={name:table[t.tensor(q,dtype=t.long)].float() for name,q in samples.items()}
        del table
    edited=blocks[0][7]
    assert float(edited[3051,762])==VALUES["native"]
    norm=lambda x,w:F.rms_norm(x,(1536,),w,1.e-5)
    @t.inference_mode()
    def trace(h,value,stop=8):
        edited[3051,762]=value
        logs=[]
        for step in range(1,stop+1):
            for layer,(n,Wq,Wk,Wv,Wo,nf,gate,up_mat,down) in enumerate(blocks):
                before=h
                x=norm(h,n)
                heads=att(*(F.linear(x,w) for w in (Wq,Wk,Wv)),cs,sn,128)
                h=h+F.linear(heads,Wo)
                x=norm(h,nf)
                pre=F.linear(x,gate)
                opened=F.silu(pre)
                if layer==0 and step>=3:
                    logs.append((before.numpy(),pre[...,3051].contiguous().numpy(),x[...,762].contiguous().numpy(),
                                (opened[...,3051]*x[...,762]).numpy()))
                if layer==0 and step==stop:
                    return logs
                h=h+F.linear(opened*F.linear(x,up_mat),down)
    # A cached trajectory offers an independent implementation and different batch size.
    source=CACHE/"path-llama-validation-2-128-10-0.npy"
    prev=np.load(source,mmap_mode="r")
    logs=trace(t.tensor(prev[0,:,:12]),VALUES["native"],stop=5)
    err=max(np.linalg.norm(x-prev[i,:,:12])/np.linalg.norm(prev[i,:,:12]) for i,(x,*_) in enumerate(logs,2))
    print("cached states relative disagreement",err,flush=True)
    assert err<.0005
    return embeds,trace


def run():
    from check_ba_data import EXPECTED,draw,read,sha
    unit()
    samples,manifest=draw()
    assert manifest==read(EXPECTED)
    code=sha(Path(__file__))
    frozen=sha(EXPECTED)
    proof=sha(HERE/"check_ba_interval.py")
    arrays=weights(extra=True)
    projections=pulls(arrays[0],arrays[-1],*arrays[1:4])
    embeds,trace=implementation(samples)
    rows=[]
    if TAG.exists():
        with TAG.open("r",encoding="utf-8") as file:
            rows=list(csv.DictReader(file))
        assert all(r["proof"]==proof and r["script"]==code and r["inputs"]==frozen for r in rows)
    print("loaded",elapsed(),len(rows),flush=True)
    for name in DOMAINS:
        for mode,weight in VALUES.items():
            for begin in range(0,16,BS):
                prior=[r for r in rows if r["sample"]==name and r["mode"]==mode and int(r["batch"])==begin]
                if prior:
                    assert len(prior)==BS*6
                    continue
                batch=embeds[name][begin:begin+BS]
                records=trace(batch,weight)
                assert len(records)==6
                for step,(h,g,x,mag) in enumerate(records,3):
                    prices,flo=reference(h[:,0,:].astype("d"),*arrays)
                    for j in range(len(batch)):
                        state=h[j].astype("d")
                        f0=abs(float(mag[j,0]))
                        ok=np.zeros(63,dtype=bool)
                        if prices[j]>0:
                            upper=verdict(state,projections,arrays[0],arrays[-1],prices[j])
                            ok=upper<0
                        observed=TARGET*abs(mag[j,1:].astype("d"))<f0
                        disagreement=int((ok&~observed).sum())
                        rows.append(dict(sample=name,mode=mode,batch=begin,row=begin+j,step=step,count=63,
                              passed=int(ok.sum()),observed=int(observed.sum()),mismatch=disagreement,
                              positive=int((g[j,1:]>0).sum()),first_positive=int(g[j,0]>0),g0=float(g[j,0]),
                              x0=float(x[j,0]),f0=f0,floor=float(flo[j]),zero_floor=int(not prices[j]>0),
                              flags="".join(map(str,ok.astype(int))),state_sha=hashlib.sha256(h[j].tobytes()).hexdigest(),
                              inputs=frozen,script=code,proof=proof))
                write("ba-transfer-partial",rows)
                (HERE/"ba-transfer-partial.csv").replace(TAG)
                print(name,mode,begin,len(rows),"elapsed",elapsed(),flush=True)
    return rows


def summary():
    with TAG.open("r",encoding="utf-8") as f:raw=list(csv.DictReader(f))
    assert len(raw)==len(DOMAINS)*len(VALUES)*16*6
    keyed={(r["sample"],r["mode"],int(r["row"]),int(r["step"])):r for r in raw}
    assert len(keyed)==len(raw)
    for r in raw:
        assert int(r["count"])==len(r["flags"])==63 and r["flags"].count("1")==int(r["passed"])
    fields=("passed","observed","positive","first_positive","mismatch","zero_floor")
    results=[];by_doc=[]
    for j,key in enumerate(DOMAINS):
        rng=np.random.default_rng(206505+j)
        w=rng.multinomial(16,[1/16]*16,size=20000)/16.
        for start,end in [(3,8),(3,6)]+[(s,s) for s in range(3,9)]:
            candidates={}
            for mode in VALUES:
                table=np.array([[[int(keyed[key,mode,i,s][q]) for q in fields] for s in range(start,end+1)]
                                for i in range(16)],dtype=np.int64)
                values=table.sum(1)
                n=(end-start+1)*63
                for i,rec in enumerate(values):
                    by_doc.append(dict(sample=key,mode=mode,start=start,end=end,row=i,n=n,**dict(zip(fields,rec))))
                candidates[mode]=values[:,0]/n
                low,high=np.quantile(w@candidates[mode],[.025,.975])
                a=dict(sample=key,mode=mode,start=start,end=end,n=16*n,**dict(zip(fields,values.sum(0))),
                       fraction=candidates[mode].mean(),lo=low,hi=high)
                results.append(a)
                if start!=end:print(a)
            diff=candidates["minus24"]-candidates["native"]
            low,high=np.quantile(w@diff,[.025,.975])
            results.append(dict(sample=key,mode="minus24_difference",start=start,end=end,n=16*n,
                           **{q:None for q in fields},fraction=diff.mean(),lo=low,hi=high))
    write("ba-transfer-means",results);write("ba-transfer-documents",by_doc)
    for mode,end in [("native",8),("minus24",6)]:
        targets=[r for r in results if r["mode"]==mode and r["start"]==3 and r["end"]==end and r["sample"]!="noise"]
        assert len(targets)==3
        print("criterion",mode,end,all(r["fraction"]>=.90 for r in targets),
              [round(float(r["fraction"]),4) for r in targets])


if __name__=="__main__":
    if "--test" in sys.argv:unit()
    if "--run" in sys.argv:run()
    if "--summary" in sys.argv or "--run" in sys.argv:summary()
