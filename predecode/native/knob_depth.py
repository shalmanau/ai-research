"""Nested selection of one value (per requested budget) on an independent synthetic passage.
The fitted policy changes just one static BF16 and the number of recurrent calls.
"""
from knob_curve import *
from knob_model import Llama,readout
from knob_docs import choose,digest
def hidden(m,u,value,max_steps=14):
    op=dial(value);set_value(m,op)
    try:return m.trajectory(u,max_steps)[0]
    finally:set_value(m,op,True)
def score(m,X,values,steps):
    assert ORIGINAL in values and 10 in steps
    ref=m.trajectory(X,10)[0][-1]
    ref=m.exit(ref)
    rows=[]
    for val in values:
        z=hidden(m,X,val,max(steps))
        y=t.stack([m.exit(z[k]) for k in steps])
        rows.append(readout(m,ref,X,y))
    return np.stack(rows)
@t.inference_mode()
def fit(m,root,quick=False):
    L=10 if quick else 64
    U=np.random.default_rng(873519).integers(0,128000,(1,L),dtype=np.int64)
    values=((-24.,ORIGINAL,24.) if quick else LEVELS)
    steps=((8,10,12) if quick else STEPS)
    X=t.as_tensor(U,device=m.dev)
    tic=time.monotonic()
    P=score(m,X,values,steps)
    assert np.isfinite(P).all()
    np.savez_compressed(root/'calibration.npz',inputs=U,values=values,steps=steps,stats=P)
    M=P.mean((2,3),dtype='d')
    start=list(values).index(ORIGINAL)
    assert M[start,steps.index(10),3]<1.e-5
    cfg={};rows=[]
    for j,k in enumerate(steps):
        ix=min(range(len(values)),key=lambda i:(M[i,j,3],abs(values[i]-ORIGINAL),values[i])) if k!=10 else start
        cfg[str(k)]=values[ix]
        for i,v in enumerate(values):
            r=M[i,j]
            rows.append(dict(depth=k,weight=v,base=int(i==start),best=int(i==ix),kl=r[3],nll=r[2],agreement=r[0]))
        print('BD select',k,cfg[str(k)],round(float(M[start,j,3]),5),round(float(M[ix,j,3]),5),flush=True)
    save_csv(root/'calibration.csv',rows)
    (root/'selection.json').write_text(json.dumps(cfg,indent=2))
    print('training seconds',time.monotonic()-tic,flush=True)
    return cfg
@t.inference_mode()
def run(dest,dev,quick=False):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    m=Llama(dev)
    cfg=fit(m,dest,quick)
    steps=[int(k) for k in cfg]
    values=sorted(set(cfg.values())|{ORIGINAL,-24.,-19.375})
    proof=json.load(open('signals/new.json'))
    (dest/'sources.json').write_text(json.dumps(proof,indent=2))
    tags=['news','squad','tiny','test'] if not quick else ['news']
    tic=time.monotonic()
    for tag in tags:
        U,metadata=choose(m.tok,tag,proof['skip'])
        assert digest(U)==proof[tag]['hash'] and metadata==proof[tag]['rows']
        if quick:U=U[:1,:10]
        samples=[];name=dest/(tag+'.npz')
        for i in range(0,len(U),4):
            q=t.as_tensor(U[i:i+4],device=m.dev)
            result=score(m,q,values,steps)
            assert np.isfinite(result).all()
            assert np.abs(result[values.index(ORIGINAL),steps.index(10),:,:,3]).max()<2e-5
            samples.append(result)
            np.savez_compressed(name,stats=np.concatenate(samples,axis=2),values=values,steps=steps)
            print(tag,i+len(q),result.shape,round(time.monotonic()-tic,2),flush=True)
