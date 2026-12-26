"""IFM Ouro. External continuation tasks in matched full precision. Raw per-item scores archived."""
from ourdata import *
from ouro_stream import t,F,core,move,check,bench,advance,direct,sys,time,gc
from assess import padded,read_positions,save
from pathlib import Path
import math,concurrent.futures as cf,platform,os,traceback
def alternatives(m,u,key):
    # k=3 and k=4 for the same trajectory, except for the first input embedding.
    h=m.enter(u);r1=m.step(h);r2=m.step(r1);r3=m.step(r2)
    a=m.layer(r3,0)
    b=m.layers(a,range(1,7))
    r4=m.layers(b,range(7,28))
    yield 'full',m.read(r4)
    yield 'raw3',m.read(r3)
    yield 'last1',m.read(m.layer(r3,27))
    yield 'next7',m.read(b)
    yield 'repeat',m.read(2*r3-r2)
    yield 'do-early',1.5*m.read(r4)-.5*m.read(r2)
    iso=m.trace(u[:,:1],3)
    x=t.cat((iso[2],h[:,1:]),1)
    for j in range(3):x=m.step(x)
    yield 'H2',m.read(x)
    yield 'H2at4',m.read(m.step(x))
    if key=='lambada':
        for name,value in [('H1',iso[1]),('H3',iso[3])]:
            x=t.cat((value,h[:,1:]),1)
            for _ in range(3):x=m.step(x)
            yield name,m.read(x)
        assert u.shape[1]>=2
        # The second token's advance can only see the first two positions.
        x=t.cat((h[:,:1],m.trace(u[:,:2],2)[2][:,1:2],h[:,2:]),1)
        for _ in range(3):x=m.step(x)
        yield 'pos1',m.read(x)
def batch_eval(m,batch,key):
    u,take,target=padded(batch,m.dev)
    pool={name:x.flatten(0,1).index_select(0,take) for name,x in alternatives(m,u,key)}
    scores=read_positions(m,target,pool,block=72)
    assert np.isfinite(scores).all() and scores[...,3].min()>-1.e-4
    idx=np.cumsum([0]+[r.size for r in batch[:-1]])
    reduced=np.add.reduceat(scores.astype('d'),idx,axis=1)
    exact=np.minimum.reduceat(scores[:,:,1],idx,axis=1)
    return list(pool),np.concatenate((reduced,exact[:,:,None]),2).transpose(1,0,2),scores
def task(dest,m,rows,key,budget):
    collection=[];acc=[];token=[];tic=time.monotonic()
    for i,b in enumerate(chunks(rows,budget)):
        names,sums,allvalues=batch_eval(m,b,key)
        if not i:labels=names
        assert labels==names
        collection+=b;acc.append(sums);token.append(allvalues)
        if i%50==0:print(m.dev,key,len(collection),'of',len(rows),round(time.monotonic()-tic,2),flush=True)
    save(dest/(key+'-0.npz'),collection,labels,acc,token)
    print(m.dev,key,'finished',len(rows),round(time.monotonic()-tic,2),flush=True)
@t.inference_mode()
def tiny():
    from items import Entry
    t.manual_seed(614433)
    m,_=core.tiny('ouro',t.float32)
    move(m,'cpu');m.unembed=m.logits
    rng=np.random.default_rng(16)
    records=[Entry(i,str(i),0,0,rng.integers(0,m.V,size=i+8).tolist(),7,1,0) for i in range(6)]
    refkeys=None
    for name in ['lambada','arc']:
        keys,sums,allpoints=batch_eval(m,records,name)
        for j,r in enumerate(records):
            ids=t.as_tensor([r.sequence[:-1]])
            a,b,c=batch_eval(m,[r],name)
            assert a==keys
            assert np.max(abs(b[0]-sums[j]))<.0002
            bank=dict(alternatives(m,ids,name))
            for key,steps,lead in [('full',4,0),('raw3',3,0),('H2',3,2),('H2at4',4,2)]:
                t.testing.assert_close(bank[key],direct(m,ids,steps,lead))
        print('verified',name,'arms',len(keys),'max metric',float(sums.max()),flush=True)
    check(m)

@t.inference_mode()
def run(dest,plan):
    import copy
    root=Path('cache/bn-assets');root.mkdir(parents=True,exist_ok=True)
    t.backends.cuda.matmul.allow_tf32=False
    ng=t.cuda.device_count()
    if not ng:raise RuntimeError('the full task run requires a GPU')
    tok=tokenizer();data={}
    for tag in TASKS:
        data[tag],desc=cases(tok,tag)
        assert desc==plan[tag],tag
    baseline=core.load('ouro',root,dest)
    assert baseline.L==4 and len(baseline.r)==28 and not len(baseline.c)
    # Run the separate, unfused, real-valued formula on CPU on compact probes.
    ids=t.as_tensor([q.sequence[:8] for q in data['lambada'][:2]])
    oracle={key:core.literal(baseline,ids,head=lead,k=k) for key,k,lead in
                      [('full',4,0),('raw3',3,0),('H2',3,2),('H2at4',4,2)]}
    devices=['cuda:'+str(j) for j in range(min(2,ng))]
    models=[]
    for dev in devices:
        t.cuda.set_device(dev)
        m=move(copy.copy(baseline),dev)
        m.unembed=m.logits
        models.append(m)
    del baseline;gc.collect()
    verifications={}
    for m in models:
        t.cuda.set_device(m.dev)
        h=dict(alternatives(m,ids.to(m.dev),'lambada'))
        errors={k:float(((h[k].cpu()-ref).norm(dim=-1)/ref.norm(dim=-1)).max()) for k,ref in oracle.items()}
        assert max(errors.values())<.0004,errors
        verifications[m.dev]=dict(cached=check(m,True),literal=errors,device=t.cuda.get_device_name(m.dev))
        del h
    core.save(dest/'bn-check.json',dict(versions=[t.__version__,platform.python_version()],devices=verifications,
        parameter_mode='BF16 weights expanded to FP32, CUDA matmul TF32 disabled',inputs=plan))
    bench(models[0],dest)
    buckets=[['lambada','easy'],['arc','hella','human','mbpp']] if len(models)==2 else [list(TASKS)]
    @t.inference_mode()
    def worker(m,tasks):
        t.cuda.set_device(m.dev)
        for tag in tasks:
            try:task(dest,m,data[tag],tag,1792)
            except t.cuda.OutOfMemoryError:
                print(tag,'retry with smaller batches',flush=True)
                gc.collect();t.cuda.empty_cache()
                task(dest,m,data[tag],tag,768)
    with cf.ThreadPoolExecutor(len(models)) as pool:
        futures=[pool.submit(worker,m,tasks) for m,tasks in zip(models,buckets)]
        for job in futures:job.result()
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.glob('*') if p.is_file() and p.suffix in ('.npz','.json','.csv')}
    core.save(dest/'bn-files.json',files)
if __name__=='__main__':tiny()
