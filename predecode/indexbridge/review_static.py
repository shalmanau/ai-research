"""Independent follow-up to CW. Read-only caches, no saved texts or model tensors."""
from pathlib import Path
import sys,os,ctypes as ct,math,json,subprocess,tempfile,hashlib,gc,urllib.request,time
ROOT=Path(__file__).resolve().parents[1]
for place in ('cache/cflib','factcheck/cache/deps'):
    folder=ROOT/place
    if folder.is_dir():sys.path.insert(0,str(folder))
import numpy as np
import onnx as o
import onnxruntime as rt
from onnx import helper as H,numpy_helper as A,TensorProto as I
from tokenizers import Tokenizer
import pyarrow as pa,pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
def digest(b):return hashlib.sha256(b).hexdigest()
def get(spec,cache=None):
    url,digest_,length=spec
    if cache is not None and cache.exists():
        p=cache.read_bytes()
        assert digest(p)==digest_ and len(p)==length
        return p
    fail=[]
    for tail in ('','?download=true',''):
        try:
            with urllib.request.urlopen(url+tail,timeout=80) as fd:
                body=fd.read()
            if len(body)==length and digest(body)==digest_:return body
            fail.append('mismatched hash or length')
        except OSError as e:fail.append(type(e).__name__)
        time.sleep(2)
    raise RuntimeError(fail)
def inputs(name):
    meta=json.loads((ROOT/'factcheck/multi_files.json').read_text())
    mini=name=='minilm'
    if mini:
        url='https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768/resolve/b95119ce93d3e065de6214e38cd4a97b0f2f2c6d/'
        mod=dict(task='rte',pad=1,files=dict(
            s8=[url+'onnx/model_qint8_avx512_vnni.onnx','449024a8711a3e655cad410cb2192158f9897fc2a32b65dbb817922351150db7',82823065],
            tokenizer=[url+'tokenizer.json','82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6',1356048]))
    else:mod=meta['models'][name]
    task=meta['tasks'][mod['task']]
    features=task['fields']
    assert features[0]=='idx' and 'label' not in features
    samples=pq.ParquetFile(pa.BufferReader(get(task['file']))).read(columns=features,use_threads=False).to_pylist()
    assert len(samples)==task['rows']
    if not mini:
        samples.sort(key=lambda t:digest(('multi|'+mod['task']+'|'+str(t['idx'])).encode()))
        samples=samples[:task['limit']]
    tok=Tokenizer.from_str(get(mod['files']['tokenizer'],ROOT/'factcheck/cache/nli/tokenizer.json' if mini else None).decode())
    tok.no_padding();tok.enable_truncation(max_length=256)
    rows=[]
    for r in samples:
        enc=tok.encode(*(r[c] for c in features[1:]))
        rows.append((int(r['idx']),enc.ids,enc.type_ids))
    rows.sort(key=lambda rec:(len(rec[1]),0 if mini else rec[0]))
    step=6 if mini else 8
    groups=[rows[i:i+step] for i in range(0,len(rows),step)]
    def pick(items):
        n=min(len(items),16 if mini else 12)
        return [items[round(i*(len(items)-1)/(n-1))] for i in range(n)] if n>=2 else list(items)
    ix=pick(range(len(groups)))
    test=pick([i for i in range(len(groups)) if i not in ix])
    assert not set(ix)&set(test)
    blob=get(mod['files']['s8'],ROOT/'factcheck/cache/nli/onnx/model_qint8_avx512_vnni.onnx' if mini else None)
    return blob,groups,mod['pad'],(ix,test)
def build():
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
        file=Path(temp)/'audit.so'
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','review_static.cpp','-o',str(file)],env={**os.environ,'TMPDIR':temp},check=True)
        fun=ct.CDLL(str(file)).audit_peak
        fun.argtypes=[ct.c_int]*3+[ct.c_void_p]*3
        fun.restype=ct.c_int
    return fun
def session(blob):
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL;opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    for kind in ('intra','inter'):opt.add_session_config_entry(f'session.{kind}_op.allow_spinning','0')
    return rt.InferenceSession(blob,sess_options=opt,providers=['CPUExecutionProvider'])
def network(blob):
    model=o.load_model_from_string(blob)
    g=model.graph
    init={p.name:p for p in g.initializer}
    producers={k:a for a in g.node for k in a.output}
    consumers={}
    for op in g.node:
        for i in op.input:consumers.setdefault(i,[]).append(op)
    tensors={}
    def child(t,kind):
        options=[q for q in consumers[t] if q.op_type==kind]
        assert len(options)==1
        return options[0]
    replace={}
    for node,op in enumerate(g.node):
        if op.op_type!='MatMulInteger' or len(op.input)!=4:continue
        x,w,z,b=op.input
        if w not in init or init[w].data_type!=I.INT8:continue
        matrix=A.to_array(init[w])
        assert A.to_array(init[b]).max()==A.to_array(init[b]).min()==0
        assert matrix.ndim==2
        k,n=matrix.shape
        replace[w]=A.from_array((matrix.astype('i2')+128).astype('u1'),w)
        replace[b]=A.from_array(np.full_like(A.to_array(init[b]),128,dtype='u1'),b)
        if n!=4*k:continue
        source=producers[x]
        assert source.op_type=='DynamicQuantizeLinear'
        assert source.output[2]==z
        cast=child(op.output[0],'Cast');mul=child(cast.output[0],'Mul')
        scalename=next(key for key in mul.input if key!=cast.output[0])
        scaler=producers[scalename]
        assert scaler.op_type=='Mul' and source.output[1] in scaler.input
        sw=A.to_array(init[next(q for q in scaler.input if q in init)]).astype('f8').reshape(-1)
        assert np.min(sw)>0 and sw.size in (1,n)
        tensors[node]=(matrix.copy(),sw,*source.output)
        for t,kind in zip(source.output,[I.UINT8,I.FLOAT,I.UINT8]):
            if t not in {q.name for q in g.output}:g.output.append(H.make_tensor_value_info(t,kind,None))
    for k,v in replace.items():
        assert all(w.op_type=='MatMulInteger' for w in consumers[k])
        init[k].CopyFrom(v)
    assert tensors
    return model.SerializeToString(),tensors
def make_rules(w,sw):
    w=w.astype('i4')
    p=w[::2]+w[1::2]
    neg=p< -128
    bad=(p>128)|neg
    i,j=np.nonzero(bad)
    h=p[i,j]
    def drift(z):
        u=z*h
        return np.bincount(j,weights=np.clip(u,-32768,32767)-u,minlength=w.shape[1])
    tab=np.stack([drift(z) for z in range(128,256)])
    envelope=tab.max(0)*sw
    worst=np.maximum(0,-32768-255*p).sum(0)*sw
    assert (worst>=envelope).all()
    rules=dict(envelope=envelope,unsafe=bad.sum(0),amplitude=np.abs(w).max(0)*sw,
               absolute_pair=np.abs(p).max(0)*sw,positive_pair=p.max(0)*sw,negative_pair=-p.min(0)*sw,
               worst=worst,negative_count=neg.sum(0),negative_excess=np.maximum(0,-32768-255*p).max(0)*sw,
               scale=np.broadcast_to(sw,envelope.shape),absolute_sum=np.abs(w).sum(0)*sw,
               **{'z'+str(z):np.maximum(0,tab[z-128])*sw for z in (160,192,224,255)})
    return {k:x.astype('f8') for k,x in rules.items()},int(len(i))
def metric(signal,target):
    n=len(signal);i=int(target.argmax());peak=target[i]
    if not peak:return [None]*5
    order=np.lexsort((np.arange(n),-signal))
    b=signal[order[15]];lo=target[signal>b].max(initial=0)
    eq=np.sort(target[signal==b]);m=len(eq);slots=16-int((signal>b).sum())
    # P(largest ordinal among selected is t) = C(t-1,slots-1)/C(m,slots)
    fair=sum(max(lo,eq[t-1])*(math.comb(t-1,slots-1)/math.comb(m,slots)) for t in range(slots,m+1))
    found=int(np.flatnonzero(order==i)[0])+1
    num=int((signal>signal[i]).sum());share=int((signal==signal[i]).sum())
    return [found,float(target[order[:16]].max()/peak),float(fair/peak),min(1,max(0,(16-num)/share)),int(order[0])]
def batch(group,pad,inputs):
    w=max(len(r[1]) for r in group)
    raw={}
    for var in inputs:
        name=var.name
        a=np.full((len(group),w),pad if name=='input_ids' else 0,dtype=np.int64 if var.type=='tensor(int64)' else np.int32)
        for ix,(_,ids,ty) in enumerate(group):
            a[ix,:len(ids)]=ids if name=='input_ids' else (ty if name=='token_type_ids' else 1)
        raw[name]=a
    return raw
def run(name,lib):
    tic=time.monotonic()
    blob,groups,pad,sets=inputs(name)
    h=digest(blob)
    print(name,'model verified',len(blob),'s',round(time.monotonic()-tic,1),flush=True)
    full,info=network(blob);del blob;gc.collect()
    rules={node:make_rules(w,sw) for node,(w,sw,*_) in info.items()}
    ort=session(full);del full;gc.collect()
    result=dict(model=name,sha=h,batches=sets,version=rt.__version__,layers=len(info),tests=[])
    for split,ixs in enumerate(sets):
        target={node:np.zeros(w.shape[1]) for node,(w,*_) in info.items()}
        zero={node:[] for node in info}
        samples=[]
        rows=0
        for bi in ixs:
            data=batch(groups[bi],pad,ort.get_inputs())
            samples.extend([i for i,_,_ in groups[bi]])
            val={a.name:t for a,t in zip(ort.get_outputs(),ort.run(None,data))}
            mask=data['attention_mask'].astype(bool).reshape(-1)
            rows+=int(mask.sum())
            for node,(w,sw,xn,sn,zn) in info.items():
                k,n=w.shape
                x=np.ascontiguousarray(val[xn].reshape(-1,k)[mask])
                assert x.dtype==np.uint8 and w.flags.c_contiguous
                peak=np.zeros(n,dtype='i4')
                checked=lib(k,n,len(x),w.ctypes.data,x.ctypes.data,peak.ctypes.data)
                assert checked==rules[node][1]
                sx=float(np.asarray(val[sn]).item())
                zero[node].append(int(np.asarray(val[zn]).item()))
                target[node]=np.maximum(target[node],peak*(sw*sx))
                if split==0 and bi==ixs[0]:
                    p=x[:1].astype('i4').T*w.astype('i4')
                    p=(p[::2]+p[1::2])
                    q=(np.clip(p,-32768,32767)-p).sum(0)
                    assert (peak>=q).all()
                    one=peak.copy();lib(k,n,1,w.ctypes.data,x.ctypes.data,one.ctypes.data)
                    assert np.array_equal(one,q.clip(0))
        result['tests'].append(dict(split=split,indices_digest=digest(json.dumps(samples).encode()),
              inputs=len(samples),valid_rows=rows,nodes=[dict(node=n,truth=int(v.argmax()),peak=float(v.max()),
              truth_sha=digest(v.astype('<f8').tobytes()),envelope_sha=digest(rules[n][0]['envelope'].astype('<f8').tobytes()),
              zero=zero[n],stats={r:metric(sig,v) for r,sig in rules[n][0].items()}) for n,v in target.items()]))
        print(name,split,rows,'rows',len(info),'layers',round(time.monotonic()-tic,1),'s',flush=True)
    return result
if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    lib=build()
    failed=[]
    for name in sys.argv[1:] or ['minilm','rte_deberta','qnli_electra','mrpc_roberta','sst_distilbert']:
        try:
            out=run(name,lib)
            Path('review_static_'+name+'.json').write_text(json.dumps(out))
        except Exception as e:
            import traceback
            traceback.print_exc();failed.append(name)
            print(name,'failed',type(e).__name__,flush=True)
        gc.collect()
    if failed:raise RuntimeError(failed)
