"""Replay AU on its original 24 books to factor out arbitrary readout temperatures."""
from pathlib import Path
import sys,os,time,json,hashlib
from check_au_hull import gram,solve,centered_teacher,HERE
import numpy as np
ROOT=HERE.parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/"native"))
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import torch as t
from lockstep import replay,Arm,get_buffer
from longtexts import documents,digest
from llama import Llama
from test_cache import tiny
from source import sha
STORAGE=ROOT/"data/lockone"
ORDER=[Arm(a,a,b,b) for a,b in [(0,0),(2,0),(0,2),(2,2)]]
FILE=HERE/"au-projective.npz"
MODEL="17078184f88fd28200b3e2dc226f23d4dbdc60aa91aa4504728e519e77fc97e0"
CHUNK=6


def books(m,setup):
    raw,_=documents("pg")
    rows=setup["book_offsets"]
    assert len(set(q[0] for q in rows))==24
    assert not set(k for k,i in rows)&set(setup["excluded"])
    ids=[]
    for book,start in rows:
        tokens=m.tok.encode(raw[book],add_special_tokens=False).ids
        ids.append(tokens[start:start+128])
    out=np.asarray(ids,dtype=np.int64)
    assert digest(out)==setup["book"]
    return out


def relative_gram(x):
    y=x.astype("d")
    r=np.linalg.norm(y,axis=2).mean(1)
    return gram(y/r[:,None,None])


@t.inference_mode()
def one(m,w,start=32):
    assert w.ndim==2 and len(w)==1
    ref,hist=get_buffer(m,w[:,:-1])
    hidden=replay(m,w[:,:-1],hist,ORDER,start)
    n=w.shape[1]-start-1
    assert hidden.shape==(4,1,n,m.D)
    h=hidden[:,0].transpose(0,1)
    goal=ref[0,start:]
    x=m.exit(t.cat([h,goal[:,None]],1))
    row=dict(before=relative_gram(h.numpy()),after=relative_gram(x[:,:4].numpy()))
    score=[];matrix=[]
    for i in range(0,n,CHUNK):
        index=slice(i,i+CHUNK)
        logits=m.unembed(x[index])
        y=w[0,start+1:][index]
        lp=logits.log_softmax(-1)
        tp=lp[:,-1:]
        top=lp.argmax(-1)
        tc=lp.gather(2,y[:,None,None].expand(-1,5,1))[:,:,0]
        s=t.stack([top==top[:,-1:],top==y[:,None],-tc,(tp.exp()*(tp-lp)).sum(-1)],-1)
        z=logits.numpy()
        contrasts=centered_teacher(z[:,:4],y.numpy(),z[:,-1])
        matrix.append(gram(contrasts))
        score.append(s.numpy().astype("d"))
    row.update(stats=np.concatenate(score),odds=np.concatenate(matrix))
    assert all(v.shape==(n,4,4) for k,v in row.items() if k!="stats")
    assert row["stats"].shape==(n,5,4)
    return row


def audit(rows,reference):
    result=np.stack([r["stats"] for r in rows])
    assert np.isfinite(result).all() and (result[:, :, -1, 0]==1.).all()
    diff=abs(result-reference[:len(result)])
    print("books",len(result),"top1 flips",diff[...,0].sum(),diff[...,1].sum(),
          "mean nll/kl diff",np.mean(diff[...,2:],axis=(0,1,2)),
          "max nll/kl diff",np.max(diff[...,2:],axis=(0,1,2)),flush=True)


def save(rows,signature):
    data={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    with FILE.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream,**data,signature=signature)
    FILE.with_suffix(".partial").replace(FILE)


def recover(signature):
    if not FILE.exists():return []
    with np.load(FILE,allow_pickle=False) as doc:
        assert doc["signature"].item()==signature
        data={k:doc[k] for k in ("before","after","stats","odds")}
    assert len(data["stats"])<=24
    return [{k:z[i] for k,z in data.items()} for i in range(len(data["stats"]))]


@t.inference_mode()
def check():
    t.manual_seed(104741)
    m=tiny()
    x=t.randint(103,(1,36))
    start=9
    row=one(m,x,start)
    states,_=m.trajectory(x[:,:-1],10)
    a=m.unembed(m.exit(states[8][:,start:]))
    b=m.unembed(m.exit(states[10][:,start:]))
    tgt=x[:,start+1:]
    def score(l):
        n=-l.log_softmax(-1).gather(2,tgt[...,None])[0,:,0].numpy()
        return n
    np.testing.assert_allclose(row["stats"][:,0,2],score(a),rtol=1.e-5,atol=1.e-5)
    np.testing.assert_allclose(row["stats"][:,-1,2],score(b),rtol=1.e-5,atol=1.e-5)
    for k in ("odds","before","after"):
        A,lo,hi,p=solve(row[k])
        assert (hi-lo).max()<1.e-5
    print("tiny full and ordinary eight passes, 26 target rows OK")


def run():
    assert sha(STORAGE/"book.npz")=="5b14d69dcf90501f87e17a9b6f11b700f26f7ce05b07edcfc846be357b59ce2b"
    assert sha(STORAGE/"sources.json")=="6338d04f8158a6b28a02ada0b9b5b45d9f32c80c1067091d8240a9656e617942"
    directory=ROOT/"cache/native/LoopLM-Llama3Arch-2x10-Muon"
    assert sha(directory/"model.safetensors")==MODEL
    assert all((directory/x).exists() for x in ("tokenizer.json","config.json"))
    assert (ROOT.parent/"deeper/cache/book.parquet").exists() or (ROOT/"cache/native/pg19.parquet").exists()
    setup=json.loads((STORAGE/"sources.json").read_text())
    with np.load(STORAGE/"book.npz",allow_pickle=False) as archive:
        methods=archive["methods"].tolist()
        idx=[methods.index(k.name) for k in ORDER]+[methods.index("full")]
        ref=archive["stats"][idx].transpose(1,2,0,3).astype("d")
        assert ref.shape==(24,95,5,4)
    signature=hashlib.sha256((MODEL+setup["book"]+sha(Path(__file__))+sha(HERE/"check_au_hull.py")).encode()).hexdigest()
    rows=recover(signature)
    if len(rows)<24:
        m=Llama("cpu")
        X=t.as_tensor(books(m,setup))
        assert X.shape==(24,128)
        for i in range(len(rows),24):
            stamp=time.monotonic()
            rows.append(one(m,X[i:i+1]))
            save(rows,signature)
            print("book",i+1,"seconds",round(time.monotonic()-stamp,3),flush=True)
    audit(rows,ref)
    print("output SHA",sha(FILE),flush=True)


if __name__=="__main__":
    t.set_num_threads(1)
    t.set_num_interop_threads(1)
    check()
    if "--run" in sys.argv:run()
