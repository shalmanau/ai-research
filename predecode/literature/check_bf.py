"""An interrupted homogeneous prefix. No local model downloads.

Only the two shared blocks and 192 chosen embeddings are used. The first
r tokens share the unrotated state, but their RoPE attention weights are
summed separately. Outputs retain gate values and diagnostics, not logits.
"""
from pathlib import Path
import numpy as np
import csv,hashlib,struct,json,os,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CACHE=ROOT/"cache/native/LoopLM-Llama3Arch-2x10-Muon"
CK=CACHE/"model.safetensors"
SHA="17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0"
J=3051
LENS=np.asarray([1,2,4,8,16,32,64,128,256,512,1024,2045])
SAMPLES=np.random.default_rng(688901).choice(128000,192,replace=False).reshape(64,3)
CHUNK=4
OUT=HERE/"bf-gate.npz"
EPS=1.e-5


def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def rope(d,length,theta,scaled=None):
    freq=theta**(-np.arange(0,d,2,dtype="d")/d)
    if scaled is not None:
        assert scaled["rope_type"]=="llama3"
        s=scaled
        smooth=np.clip((s["original_max_position_embeddings"]*freq/(2*np.pi)-s["low_freq_factor"])/
                       (s["high_freq_factor"]-s["low_freq_factor"]),0,1)
        freq*=smooth+(1.-smooth)/s["factor"]
    phase=np.arange(length)[:,None]*freq
    return np.concatenate([np.cos(phase),np.sin(phase)],axis=1)


def model():
    assert sha(CK)==SHA
    config=json.loads((CACHE/"config.json").read_text())
    assert config["head_dim"]==128 and config["rms_norm_eps"]==EPS
    assert config["num_attention_heads"]==12 and config["num_key_value_heads"]==3
    assert config["hidden_size"]==1536 and not config["use_qk_norm"]
    rot=rope(128,2048,config["rope_theta"],config.get("rope_scaling"))
    with CK.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        meta=json.loads(f.read(n))
    def read(key,slice=None):
        field=meta[key+".weight"]
        assert field["dtype"]=="BF16"
        a=np.memmap(CK,dtype="<u2",mode="r",offset=8+n+field["data_offsets"][0],shape=tuple(field["shape"]))
        if slice is not None:a=a[slice]
        return (a.astype("<u4")<<16).view("<f4").astype("d")
    X=read("model.embed_tokens",SAMPLES)
    blocks=[]
    for layer in (0,1):
        stem=f"model.layers.layers.{layer}."
        block={k:read(stem+v) for k,v in dict(inp="input_layernorm",gain="post_attention_layernorm",
             q="self_attn.q_proj",k="self_attn.k_proj",v="self_attn.v_proj",o="self_attn.o_proj",
             g="mlp.gate_proj",u="mlp.up_proj",d="mlp.down_proj").items()}
        blocks.append(block)
    assert blocks[0]["u"][J,762]==.49609375
    return X,blocks,rot


def scale(z):return 1./np.sqrt(EPS+(z*z).mean(-1,keepdims=True))


def project(x,W):
    return (x.reshape(-1,x.shape[-1])@W.T).reshape(*x.shape[:-1],W.shape[0])


def qkv(x,w,dh):
    y=x*scale(x)*w["inp"]
    heads=w["q"].shape[0]//dh
    def proj(name):
        z=project(y,w[name]).reshape(*y.shape[:-1],-1,dh)
        return z if name=="q" else np.repeat(z,heads//z.shape[-2],-2)
    return proj("q"),proj("k"),proj("v")


def ffn(x,w,final=None):
    y=x*scale(x)*w["gain"]
    if final is not None:return y@w["g"][final]
    g=project(y,w["g"])
    sig=np.exp(-np.logaddexp(0.,-g))
    return x+project(g*sig*project(y,w["u"]),w["d"])


def jffn(x,direction,w,final=None):
    """Directional derivative for all rows, with x indexed by first dimension only."""
    shape=direction.shape
    d=direction.reshape(len(x),-1,x.shape[-1])
    y=scale(x)
    a=x*y
    tangent=(d-(a[:,None]*d).mean(-1,keepdims=True)*a[:,None])*y[:,None]*w["gain"]
    if final is not None:return (tangent@w["g"][final]).reshape(shape[:-1])
    g=project(a*w["gain"],w["g"])
    u=project(a*w["gain"],w["u"])
    sig=np.exp(-np.logaddexp(0.,-g))
    dx=project(tangent,w["g"])*(u*sig*(1.+g*(1.-sig)))[:,None]
    dx+=project(tangent,w["u"])*(g*sig)[:,None]
    return (d+project(dx,w["d"])).reshape(shape)


def pair(q,k):
    """q dot R(-d) k = pair(q,k) dot concat(cos(d),sin(d))."""
    a,b=np.split(q,2,axis=-1);u,v=np.split(k,2,axis=-1)
    return np.concatenate([a*u+b*v,a*v-b*u],axis=-1)/np.sqrt(q.shape[-1])


def mixed(prefix,tail,w,rot,lengths):
    # tail [B, R, 3 variants, 3 adjacent suffix slots, D].
    B,R,A,T,D=tail.shape
    dh=rot.shape[1];H=D//dh
    _,b,v=qkv(prefix,w,dh)
    Q,K,V=qkv(tail,w,dh)
    result=[]
    for i in range(T):
        q=Q[:,:,:,i]
        tailkeys=K[:,:,:,:i+1]
        scores=(pair(q[:,:,:,None],tailkeys)*rot[i::-1,None,:]).sum(-1)
        top=scores.max(-2)
        weight=np.empty_like(top)
        for j,r in enumerate(lengths):
            # For slot i the r prefix rotations have lags i+1, ..., i+r.
            P=pair(q[:,j],b[:,None])
            raw=(P.reshape(-1,dh)@rot[i+1:i+r+1].T).reshape(B,A,H,r)
            m=np.maximum(top[:,j],raw.max(-1))
            top[:,j]=m
            weight[:,j]=np.exp(raw-m[...,None]).sum(-1)
        w0=np.exp(scores-top[:,:,:,None,:])
        w0=w0/(weight+w0.sum(-2))[:,:,:,None,:]
        residual=(w0[...,None]*(V[:,:,:,:i+1]-v[:,None,None,None])).sum(-3)
        result.append(v[:,None,None]+residual)
    attended=np.stack(result,axis=3)
    assert attended.shape==(*tail.shape[:-1],H,dh)
    return project(v.reshape(B,D),w["o"]),project(attended.reshape(tail.shape),w["o"])


def tangent(prefix,donors,w,rot,lengths):
    """Already divided by r. Last slot x. Source offsets y at -2, z at -1."""
    B,D=prefix.shape
    dh=rot.shape[1];H=D//dh
    Q,K,V=qkv(prefix,w,dh)
    _,b,v=qkv(donors,w,dh)
    # donors [B,2 from x or isolated,2 items,D].
    logweight=(pair(Q[:,None,None],b)*rot[[2,1],None,:]).sum(-1)
    scores=(pair(Q,K).reshape(-1,dh)@rot[3:].T).reshape(B,H,-1)
    logmass=np.logaddexp.accumulate(scores,axis=-1)[:,:,lengths-1].transpose(0,2,1)
    shares=np.exp(logweight[:,None]-logmass[:,:,None,None])
    assert shares.shape==(B,len(lengths),2,2,H)
    first=project((shares[...,None]*(v-V[:,None,None])[:,None]).reshape(B,len(lengths),2,2,D),w["o"])
    selfatt=project(v[:,1].reshape(B,2,D),w["o"])
    return first,selfatt


def packed(X,blocks,rot,lengths,gate):
    lengths=np.asarray(lengths,dtype=int)
    B,_,D=X.shape;R=len(lengths)
    prefix=X[:,0]
    # (y x x), (x z x), (y z x), with same homogeneous prefix.
    tail0=X[:,np.array([[1,0,0],[0,2,0],[1,2,0]])]
    tail=np.broadcast_to(tail0[:,None],(B,R,3,3,D))
    donors=np.repeat(X[:,None,1:],2,axis=1)
    e=np.zeros((B,R,2,2,D),dtype="d")
    for step in range(5):
        w=blocks[step%2]
        common,cont=mixed(prefix,tail,w,rot,lengths)
        first,selfatt=tangent(prefix,donors,w,rot,lengths)
        z=prefix+common
        u=tail+cont
        if step==4:
            g=ffn(z,w,gate)
            gtail=ffn(u[:,:,:,-1],w,gate)
            dg=jffn(z,e+first,w,gate)
            dot=(u[:,:,:,-1]*z[:,None,None]).sum(-1)
            cs=dot/(np.linalg.norm(z,axis=-1)[:,None,None]*np.linalg.norm(u[:,:,:,-1],axis=-1))
            hrel=np.linalg.norm(u[:,:,:,-1]-z[:,None,None],axis=-1)/np.linalg.norm(z,axis=-1)[:,None,None]
            return dict(base=g,actual=gtail,delta=dg,cosine=cs,relative=hrel)
        e=jffn(z,e+first,w)
        prefix=ffn(z,w)
        tail=ffn(u,w)
        att=np.stack([np.broadcast_to(common[:,None],selfatt.shape),selfatt],axis=1)
        donors=ffn(donors+att,w)
    raise RuntimeError


def direct(X,blocks,rot,r,gate):
    """Full causal attention. Rotate queries and keys separately rather than by relative lag."""
    B=len(X);D=X.shape[-1];dh=rot.shape[-1]
    four=X[:,np.array([[1,0,0],[0,2,0],[1,2,0],[0,0,0]])]
    prefix=np.broadcast_to(X[:,None,None,0,:],(B,4,r,D))
    L=r+3
    h=np.concatenate([prefix,four],axis=2).reshape(B*4,L,D)
    c,s=np.split(rot[:L,None],2,-1)
    def turn(z):
        u,v=np.split(z,2,-1)
        return np.concatenate([u*c-v*s,u*s+v*c],axis=-1).transpose(0,2,1,3)
    for step in range(5):
        w=blocks[step%2]
        Q,K,V=qkv(h,w,dh)
        weights=turn(Q)@turn(K).transpose(0,1,3,2)/np.sqrt(dh)
        weights[:,:,np.triu(np.ones((L,L),bool),k=1)]=-np.inf
        alpha=np.exp(weights-weights.max(-1,keepdims=True))
        alpha/=alpha.sum(-1,keepdims=True)
        a=(alpha@V.transpose(0,2,1,3)).transpose(0,2,1,3).reshape(h.shape)
        z=h+project(a,w["o"])
        if step==4:return ffn(z[:,-1],w,gate).reshape(B,4)
        h=ffn(z,w)


def verify(X,blocks,rot,gate,short):
    pack=packed(X,blocks,rot,short,gate)
    err=0.
    for j,r in enumerate(short):
        literal=direct(X,blocks,rot,int(r),gate)
        compact=np.column_stack([pack["actual"][:,j],pack["base"]])
        np.testing.assert_allclose(compact,literal,rtol=1.e-9,atol=1.e-8)
        err=max(err,float(abs(literal-compact).max()))
    print("uncollapsed attention checks",len(X)*4*len(short),"max gate error",err,flush=True)


def synthetic():
    r=np.random.default_rng(864006)
    D,H,d,F=24,4,6,40
    X=r.normal(size=(6,3,D))
    blocks=[]
    for j in range(2):
        m={k:r.normal(scale=.5/np.sqrt(D),size=(a,b)) for k,a,b in (
            ("q",D,D),("k",D//2,D),("v",D//2,D),("o",D,D),
            ("u",F,D),("g",F,D),("d",D,F))}
        m.update(inp=r.uniform(.7,1.3,D),gain=r.uniform(.7,1.3,D))
        blocks.append(m)
    rot=rope(d,32768,8192.)
    gate=7
    verify(X,blocks,rot,gate,[1,2,4,9,16])
    z=X[:,0];E=r.normal(size=(len(X),D))
    for head in (None,gate):
        h=2.e-5
        plus=ffn(z+h*E,m,head)
        minus=ffn(z-h*E,m,head)
        tangent=jffn(z,E,m,head)
        np.testing.assert_allclose((plus-minus)/(2*h),tangent,rtol=1.e-6,atol=1.e-8)
    lengths=np.array([32,256,2048,8192,32765])
    out=packed(X,blocks,rot,lengths,gate)
    actual=out["actual"]-out["base"][:,None,None]
    pred=out["delta"][:,:,0]
    res=actual-np.concatenate([pred,pred.sum(2,keepdims=True)],2)
    d2=actual[:,:,2]-actual[:,:,0]-actual[:,:,1]
    eps=np.max(abs(res),axis=(0,2));mixed=np.max(abs(d2),axis=0)
    print("synthetic 1st-order scaled residuals",eps*lengths**2)
    print("synthetic 2nd-order scaled interactions",mixed*lengths**2)
    assert np.max(eps*lengths**2)<1000 and eps[-1]<eps[0]/100000
    assert np.max(mixed*lengths**2)<1000 and mixed[-1]<mixed[0]/100000
    assert np.max(abs(out["cosine"]))<=1+1.e-12
    print("synthetic gate/FFN and interrupted prefix checks OK",flush=True)


def actual():
    stamp=time.monotonic()
    keys=("base","actual","delta","cosine","relative")
    result={k:[] for k in keys}
    signature=sha(Path(__file__))
    n=0
    if OUT.exists():
        with np.load(OUT,allow_pickle=False) as doc:
            assert doc["script"].item()==signature and doc["weights"].item()==SHA
            n=len(doc["base"])
            assert np.array_equal(doc["labels"],SAMPLES[:n])
            assert np.array_equal(doc["lengths"],LENS)
            result={k:[doc[k]] for k in keys}
    if n==64:return
    assert n%CHUNK==0
    X,blocks,rot=model()
    print("model SHA",SHA,"input IDs SHA",hashlib.sha256(SAMPLES.tobytes()).hexdigest(),flush=True)
    verify(X[:1],blocks,rot,J,[1,8])
    print("ready",n,round(time.monotonic()-stamp,2),flush=True)
    for begin in range(n,64,CHUNK):
        trial=packed(X[begin:begin+CHUNK],blocks,rot,LENS,J)
        assert all(np.isfinite(v).all() for v in trial.values())
        for key in keys:result[key].append(trial[key])
        stop=begin+CHUNK
        arrays={k:np.concatenate(v) for k,v in result.items()}
        assert len(arrays["base"])==stop
        with OUT.with_suffix(".partial").open("wb") as stream:
            np.savez_compressed(stream,**arrays,labels=SAMPLES[:stop],script=signature,weights=SHA,lengths=LENS)
        OUT.with_suffix(".partial").replace(OUT)
        print("saved",stop,round(time.monotonic()-stamp,2),flush=True)
    print("output SHA",sha(OUT),flush=True)


def summary():
    with np.load(OUT,allow_pickle=False) as doc:
        assert doc["script"].item()==sha(Path(__file__)) and doc["weights"].item()==SHA
        assert np.array_equal(doc["labels"],SAMPLES) and np.array_equal(doc["lengths"],LENS)
        base=doc["base"];actual=doc["actual"];delta=doc["delta"]
        cosine=doc["cosine"];relative=doc["relative"]
    assert base.shape==(64,) and actual.shape==cosine.shape==relative.shape==(64,len(LENS),3)
    assert delta.shape==(64,len(LENS),2,2)
    true=actual-base[:,None,None]
    d2=true[:,:,2]-true[:,:,0]-true[:,:,1]
    keep=base>0
    print("initial positive",int(keep.sum()),"of",len(base))
    print("base gate quartiles",np.quantile(base,[0,.25,.5,.75,1]))
    rows=[]
    for j,name in enumerate(("yxx","xzx","yzx")):
        for i,r in enumerate(LENS):
            g=actual[:,i,j]
            diff=true[:,i,j]
            forecast=delta[:,i,:,j] if j<2 else delta[:,i].sum(2)
            sel=abs(diff)>=1.e-6
            err=abs(forecast[sel]-diff[sel,None])/abs(diff[sel,None])
            exact=np.sign(forecast[sel])==np.sign(diff[sel,None])
            frac=(g[keep]>0).mean()
            scale=g[keep]/base[keep]
            y=dict(tail=name,prefix=int(r),n=int(keep.sum()),eligible=int(sel.sum()),positive=frac,
                 within10=((.9<=scale)&(scale<=1.1)).mean(),direction=(cosine[keep,i,j]>.99).mean(),
                 error=np.median(err[:,0]),alternate=np.median(err[:,1]),sign=exact[:,0].mean(),sign_alt=exact[:,1].mean(),
                 median_diff=np.median(abs(diff)),median_cos=np.median(cosine[:,i,j]),
                 median_relative=np.median(relative[:,i,j]),median_gate=np.median(g),
                 interaction=np.median(abs(d2[:,i])),sum_change=np.median(abs(true[:,i,:2]).sum(1)))
            rows.append(y)
            if name=="xzx":
                print(name,int(r),*(round(float(y[k]),5) for k in ("positive","within10","direction",
                               "error","alternate","sign","median_gate","interaction","sum_change")))
    with (HERE/"bf-gate-summary.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    a=[y for y in rows if y["tail"]=="xzx"]
    print("event boundary hypothesis",a[-1]["positive"]>=.75 and a[-1]["positive"]-a[0]["positive"]>=.5)
    print("gate prediction hypothesis",a[-1]["error"]<.5)


if __name__=="__main__":
    if "--run" in sys.argv or "--test" in sys.argv:synthetic()
    if "--run" in sys.argv:actual()
    if "--run" in sys.argv or "--summary" in sys.argv:summary()
