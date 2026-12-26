"""Static candidates for the 4+4 rows without activation lookup."""
import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
import numpy as np
from check_ba_box import CK,HERE,write
from check_ba_self import decode
from check_bd_reduced import KEYS
import json
import struct
import hashlib

SHA="17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0"


def header():
    with CK.open("rb") as f:
        digest=hashlib.sha256()
        while x:=f.read(4<<20):
            digest.update(x)
        assert digest.hexdigest()==SHA
        f.seek(0)
        n=struct.unpack("<Q",f.read(8))[0]
        doc=json.loads(f.read(n))
    def mem(j,k):
        item=doc[f"model.layers.layers.{j}."+k+".weight"]
        assert item["dtype"]=="BF16"
        return np.memmap(CK,dtype="<u2",mode="r",offset=8+n+int(item["data_offsets"][0]),shape=tuple(item["shape"]))
    return mem


def ordering(y):
    assert y.ndim==1 and np.isfinite(y).all()
    q=np.argsort(-y,kind="stable")
    r=np.empty(len(y),dtype=int);r[q]=np.arange(1,len(y)+1)
    return r,q


def calculate(mem,j):
    gain=decode(mem(j,"post_attention_layernorm"))
    G=mem(j,"mlp.gate_proj")
    U=mem(j,"mlp.up_proj")
    D=mem(j,"mlp.down_proj")
    results=[];coord=[]
    norm=lambda z:np.linalg.norm(z,axis=-1)
    for begin in range(0,len(G),128):
        r=slice(begin,begin+128)
        g=decode(G[r]);raw=decode(U[r]);d=decode(D[:,r].T)
        u=raw*gain[None];w=g*gain[None]
        wu=(u*w).sum(-1)
        wd=(d*w).sum(-1)
        score=.5*(norm(w)*norm(u)+abs(wu))
        maxima=np.stack([abs(x).max(-1) for x in (g,raw,d)]).max(0)
        results.append(np.stack([score*abs(wd)/norm(w),score*norm(d),abs(wd),maxima,
                                 norm(w),norm(u),norm(d),abs(u*w).max(-1)*norm(d)],axis=1))
        if j==0 and begin<=3051<begin+128:
            i=3051-begin
            assert raw[i,762]==.49609375
            for key,vals in dict(weight=abs(raw[i]),effective=abs(u[i]),own_column=abs(gain*d[i]),
                      largest_delta=.5*abs(gain)*(norm(w[i])+abs(w[i])),one_axis=abs(u[i]*w[i])).items():
                rank,idx=ordering(vals)
                coord.append(dict(rule=key,rank=rank[762],selected=vals[762],maximum=vals[idx[0]],
                                  best=int(idx[0]),top=" ".join(map(str,idx[:16]))))
    if coord:
        write("ba-rank-coordinates",coord)
        print("coordinate ranks",[(r["rule"],int(r["rank"])) for r in coord])
    labels=("own_bound","full_bound","own_dot","largest_weight","gate_norm","up_norm","down_norm","one_axis")
    X=np.concatenate(results)
    assert X.shape==(5376,len(labels))
    for label,values in zip(labels,X.T):
        ranks,indices=ordering(values)
        observed=ranks[list(KEYS[j])]
        row=dict(block=j,rule=label,n=len(values),hits4=int((observed<=4).sum()),hits16=int((observed<=16).sum()),
            hits64=int((observed<=64).sum()),original=" ".join(map(str,KEYS[j])),
            ranks=" ".join(map(str,observed)),top=" ".join(map(str,indices[:16])))
        print(j,label,row["ranks"],"best",indices[:4].tolist(),flush=True)
        yield row


if __name__=="__main__":
    mem=header()
    rows=[row for j in (0,1) for row in calculate(mem,j)]
    write("ba-rank",rows)
    print("primary",all(row["hits16"]>=3 for row in rows if row["rule"]=="own_bound"))
