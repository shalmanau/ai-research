"""Run one completely local benchmark with the same input IDs as portability experiment D."""
import sys,os,gc,random,json,time,platform,hashlib,gzip,statistics
from pathlib import Path
import numpy as np
from intsafe.rewrite import rewrite,shards,weights,sha,violations,matrix,o,A,H
from intsafe.packing import default
from factcheck.cpu_probe import encode,public_file,cpu_meta,checksum
def session(blob,prec=False):
    import onnxruntime as rt
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=1
    opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.intra_op.allow_spinning","0")
    opt.add_session_config_entry("session.inter_op.allow_spinning","0")
    if prec:opt.add_session_config_entry("session.x64quantprecision","1")
    return rt.InferenceSession(blob,sess_options=opt,providers=['CPUExecutionProvider'])
def raw_graph(w,za=137,to_unsigned=False):
    i=o.TensorProto
    x=H.make_tensor_value_info('X',i.UINT8,[None,w.shape[0]])
    y=H.make_tensor_value_info('Y',i.INT32,[None,w.shape[1]])
    refs=[A.from_array(np.ascontiguousarray((w.astype(np.int16)+128).astype('u1') if to_unsigned else w),'W'),
          A.from_array(np.asarray(za,'u1'),'Az'),A.from_array(np.full(w.shape[1],128 if to_unsigned else 0,'u1' if to_unsigned else 'i1'),'Bz')]
    node=H.make_node('MatMulInteger',['X','W','Az','Bz'],['Y'])
    model=H.make_model(H.make_graph([node],'raw',[x],[y],refs),ir_version=9,opset_imports=[H.make_opsetid('',17)])
    return model.SerializeToString()
def exact(a,w,za=137):
    # Every partial sum here has magnitude < 2^53. No float rounding.
    return ((a.astype(np.float64)-za)@w.astype(np.float64)).astype(np.int32)
def graph_audit(blob,cache,lib,block=128):
    model=o.load_model_from_string(blob)
    rng=np.random.default_rng(59174);records=[]
    for no,op,w in weights(model):
        k,n=w.shape
        a=rng.integers(0,256,(17,k),dtype='u1')
        a[0]=255;a[1]=0;a[2]=127;a[3]=137
        a[4]=np.where(np.arange(k)%2,255,0)
        a[5]=np.where(np.arange(k)%2,0,255)
        goal=exact(a,w)
        def run(x,y,flag=False,shift=False):
            return session(raw_graph(y,to_unsigned=shift),flag).run(None,{'X':np.ascontiguousarray(x)})[0]
        z=run(a,w);widen=run(a,w,shift=True);oprec=run(a,w,True)
        corrected=np.empty_like(z)
        identity=np.empty_like(z)
        sizes=0
        key=(no,k,n,block,sha(w.tobytes()))
        if key not in cache:cache[key]=shards(w,block,lib)
        for start,end,idx in cache[key]:
            q=w[:,start:end];zz=matrix(q,idx)
            dummy=np.pad(np.arange(k),(0,len(idx)-k),constant_values=-1)
            assert not sum(violations(zz))
            assert np.array_equal(zz[np.argsort(idx)[-k:]],q)
            sizes+=zz.size
            corrected[:,start:end]=run(a[:,idx.clip(min=0)],zz)
            identity[:,start:end]=run(a[:,dummy.clip(min=0)],matrix(q,dummy))
        r=dict(node=no,outputs=int(z.size),original=w.size,added=sizes-w.size)
        for label,out in [('ordinary',z),('widen',widen),('flag',oprec),('safe',corrected),('identity',identity)]:
            r[label]=int(np.sum(out!=goal));r[label+'_max']=int(np.max(np.abs(out-goal)))
        records.append(r)
        if len(records)%8==0:print('raw tests',len(records),'errors',[sum(x[j] for x in records) for j in ('ordinary','identity','safe','widen','flag')],flush=True)
    return records
def batch(items):
    n=max(len(t['ids']) for t in items)
    ids=np.ones((len(items),n),dtype=np.int64)
    mask=np.zeros_like(ids)
    for j,row in enumerate(items):
        ids[j,:len(row['ids'])]=row['ids']
        mask[j,:len(row['ids'])]=1
    return dict(input_ids=ids,attention_mask=mask)
def run(out,rounds=3,*,small=False):
    import onnxruntime as rt
    start=time.monotonic()
    def elapsed():return round(time.monotonic()-start,3)
    print('versions',rt.__version__,o.__version__,flush=True)
    lib=default()
    blob=public_file('s8')
    items,info=encode()
    if small:items=items[:12]
    groups=[items[j:j+6] for j in range(0,len(items),6)]
    batches=list(map(batch,groups))
    cache={}
    meta=dict(host=cpu_meta(),version=rt.__version__,ort_build=rt.get_build_info(),onnx=o.__version__,
              numpy=np.__version__,input_sha=sha(blob),tokens=info,n=len(items),
              packages=len(groups),rounds=rounds,ids=[v['idx'] for v in items])
    record=dict(metadata=meta,runs={},complete=False)
    def save():
        record['elapsed']=elapsed()
        data=json.dumps(record,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
        tmp=out.with_suffix('.partial')
        tmp.write_bytes(gzip.compress(data,mtime=0));tmp.replace(out)
    # First do arithmetic from 17 test vectors per actual weight matrix.
    record['arithmetic']=graph_audit(blob,cache,lib)
    save()
    print('raw projection cells',sum(k['outputs'] for k in record['arithmetic']),
          'differences',{q:sum(k[q] for k in record['arithmetic']) for q in ['ordinary','safe','widen','flag','identity']},elapsed(),flush=True)
    def make(kind):
        t=time.perf_counter()
        if kind in ('ordinary','flag','fp32','u8','copy'):
            code=blob if kind not in ('u8','fp32') else public_file(kind)
            if kind=='copy':code=o.load_model_from_string(code).SerializeToString()
            report=dict(bytes=len(code),output_sha=sha(code),mode=kind)
        else:
            width=256 if kind=='safe256' else 128
            mode='safe' if kind in ('safe','safe256') else kind
            code,report=rewrite(blob,mode,width,lib,cache)
        before=time.perf_counter();s=session(code,kind=='flag')
        report['make_s']=before-t;report['load_s']=time.perf_counter()-before
        return s,report
    arms=['ordinary','flag','safe','random','identity','widen','safe256','copy','u8','fp32']
    if small:arms=arms[:-2]
    gen=random.Random(826304)
    gen.shuffle(arms)
    sessions={}
    for name in arms:
        gc.collect()
        s,report=make(name)
        sessions[name]=s
        for j in [0,len(batches)//2,-1]:s.run(None,batches[j])
        record['runs'][name]=dict(design=report,times=[],repeats=[])
        print('loaded',name,'bytes',report['bytes'],'elapsed',elapsed(),flush=True)
    save()
    orders=[]
    for rep in range(rounds):
        order=list(arms)
        if rep%2:order=list(reversed(orders[-1]))
        else:gen.shuffle(order)
        orders.append(order);record['orders']=orders
        for mode in order:
            gc.collect();data=record['runs'][mode];s=sessions[mode]
            times=[];result=[]
            for b in batches:
                t=time.perf_counter()
                z=s.run(None,b)[0]
                times.append(time.perf_counter()-t)
                assert z.shape==(len(b['input_ids']),3) and np.isfinite(z).all()
                result.append(z)
            z=np.concatenate(result,axis=0)
            if not rep:data['logits']=z.tolist()
            assert np.array_equal(z,np.asarray(data['logits']))
            data['repeats'].append(sha(z.astype('<f4').tobytes()))
            data['times'].append(times)
            save()
            print(rep,mode,round(sum(times),3),'classes',np.bincount(z.argmax(1),minlength=3).tolist(),elapsed(),flush=True)
    record['complete']=True;save();print('finished',elapsed(),flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3,small='--small' in sys.argv)
