"""Full-network execution and paired wall/CPU timings for the fused AVX2 operator."""
from pathlib import Path
import time,os,gc,sys,random,json,platform,gzip
from intsafe.transfer import batch,encode,public_file,cpu_meta
from intsafe.fused import convert,open_session,sha,o,np
import onnxruntime as rt
def write(dst,doc):
    dst=Path(dst);tmp=dst.with_suffix('.tmp')
    b=json.dumps(doc,ensure_ascii=True,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
    tmp.write_bytes(gzip.compress(b,mtime=0));tmp.replace(dst)
def dataset():
    items,info=encode()
    return public_file('s8'),info,[r['idx'] for r in items],[batch(items[i:i+6]) for i in range(0,len(items),6)]
def configure(name,blob,so,cache,alternate=None):
    if name in ('ordinary','flag'):return blob,None,name=='flag',{}
    if name=='widen':
        from intsafe.rewrite import rewrite
        g,r=rewrite(blob,'widen')
        return g,None,False,r
    if name.startswith('safe') or name.startswith('direct') or name.startswith(('reflect','split','shift')):
        mode=name.split('_')[0]
        block=int(name.split('_')[1]) if '_' in name else 128
        mr=int(name.split('_')[2]) if name.count('_')>=2 else 4
        p,r=convert(blob,so,mode=mode,block=block,mr=mr,cache=cache)
        return p,so,False,r
    if alternate:return alternate(name,blob,so,cache)
    raise ValueError(name)
def evaluate(dst,so,source,rounds,modes,alternate=None,tag='rte',seed=891534):
    st=time.monotonic()
    def elapsed():return round(time.monotonic()-st,3)
    blob,info,indices,batches=source
    meta=dict(host=cpu_meta(),version=rt.__version__,ort_build=rt.get_build_info(),onnx=o.__version__,
              numpy=np.__version__,input_sha=sha(blob),tokens=info,n=len(indices),tag=tag,
              packages=len(batches),rounds=rounds,ids=indices,library=sha(Path(so).read_bytes()) if so is not None else None)
    record=dict(metadata=meta,runs={},orders=[],complete=False)
    sessions={};cache={}
    for mode in modes:
        gc.collect()
        p,lib,prec,r=configure(mode,blob,so,cache,alternate)
        r['bytes']=len(p);r['output_sha']=sha(p)
        t=time.perf_counter()
        sess=open_session(p,lib,prec)
        r['load_s']=time.perf_counter()-t
        sessions[mode]=sess
        del p
        for j in [0,len(batches)//2,-1]:
            sess.run(None,batches[j])
        record['runs'][mode]=dict(design=r,times=[],cpu=[],repeats=[])
        print('warm',mode,r.get('mats'),r.get('extra'),r.get('flips'),elapsed(),flush=True)
    del cache
    rng=random.Random(seed)
    for rep in range(rounds):
        names=list(modes)
        if rep%2:names=list(reversed(record['orders'][-1]))
        else:rng.shuffle(names)
        record['orders'].append(names)
        outputs={k:[] for k in modes}
        for mode in modes:
            record['runs'][mode]['times'].append([])
            record['runs'][mode]['cpu'].append([])
        # Paired block, order balanced by batch within a trial and reversed in the next.
        for j,b in enumerate(batches):
            offset=j%len(names) if not rep%2 else (-j)%len(names)
            order=names[offset:]+names[:offset]
            for name in order:
                x=record['runs'][name]
                c=time.process_time();t=time.perf_counter()
                z=sessions[name].run(None,b)[0]
                x['times'][-1].append(time.perf_counter()-t);x['cpu'][-1].append(time.process_time()-c)
                assert np.isfinite(z).all() and len(z)==len(b['input_ids'])
                outputs[name].append(z)
            if (j+1)%10==0:print('paired',rep,j+1,len(batches),elapsed(),flush=True)
        for name in modes:
            x=record['runs'][name];v=np.concatenate(outputs[name],axis=0)
            if rep==0:x['logits']=v.tolist()
            assert np.array_equal(v,np.asarray(x['logits']))
            x['repeats'].append(sha(v.astype('<f4').tobytes()))
            pred=v.argmax(1) if v.shape[1]>1 else (v[:,0]>=0).astype(int)
            print('summary',rep,name,[round(sum(x[k][-1]),3) for k in ('times','cpu')],np.bincount(pred).tolist(),elapsed(),flush=True)
        record['elapsed']=elapsed();record['complete']=rep+1==rounds;write(dst,record)
    return record
if __name__=='__main__':
    dst,lib=sys.argv[1:3]
    rounds=int(sys.argv[3]) if len(sys.argv)>3 else 2
    evaluate(dst,lib,dataset(),rounds,sys.argv[4:] or ['ordinary','flag','direct','safe','reflect'])
