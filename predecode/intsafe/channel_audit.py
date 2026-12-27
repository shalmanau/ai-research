"""CW. Predict which output column will see the largest positive perturbation, without text data."""
from pathlib import Path
import numpy as np
from intsafe.causal import partial,persist
from intsafe.transfer import o,H,A,sha,weights,public_file,encode,cpu_meta,session,batch,raw_graph
from intsafe.runner import dataset
from intsafe.combined import transfer
import gc,sys,os,time,ctypes as ct,subprocess
from scipy.special import ndtr
I=o.TensorProto
TASKS=['minilm','rte_deberta','qnli_electra','mrpc_roberta','sst_distilbert']
def compile_accumulator(path):
    out=Path(path).resolve()/'cw_differences.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fPIC','-shared',
                   str(Path(__file__).with_name('cw_integer.cpp')),'-o',str(out)],check=True)
    lib=ct.CDLL(str(out))
    lib.excess.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int]
    lib.excess.restype=ct.c_int64
    return lib
def manual(lib,x,w):
    m,k=x.shape;z,n=w.shape
    assert k==z and x.dtype==np.uint8 and w.dtype==np.int8
    assert x.flags.c_contiguous and w.flags.c_contiguous and k<=16384 and k%2==0
    d=np.zeros((m,n),'i4')
    count=lib.excess(x.ctypes.data,w.ctypes.data,d.ctypes.data,m,k,n)
    assert count>=0
    return d,count
def coefficients(model):
    g=model.graph
    byout={s:n for n in g.node for s in n.output}
    children={}
    for t in g.node:
        for i in t.input:children.setdefault(i,[]).append(t)
    init={p.name:p for p in g.initializer}
    for i,op,w in weights(model):
        k,n=w.shape
        if n!=4*k:continue
        parent=byout[op.input[0]]
        assert parent.op_type=='DynamicQuantizeLinear'
        assert op.input[2]==parent.output[2]
        mult=None
        for t in children[op.output[0]]:
            if t.op_type!='Cast':continue
            for b in children[t.output[0]]:
                if b.op_type=='Mul':mult=b
        assert mult is not None
        scale=next(byout[h] for h in mult.input if h in byout and byout[h].op_type=='Mul')
        assert parent.output[1] in scale.input
        sw=A.to_array(init[next(q for q in scale.input if q in init)]).reshape(-1).copy()
        assert len(sw) in (1,n) and np.min(sw)>0
        # The affine output of the real graph supplies a preactivation. The GELU control is evaluated
        # with the exact scalar formula for all files, separately from any fused approximation.
        add=next((v for v in children[mult.output[0]] if v.op_type=='Add'),None)
        assert add is not None
        names=[op.input[0],op.input[2],parent.output[1],op.output[0],add.output[0]]
        yield i,op.name,w.copy(),sw,names

def raw_model(w):
    from onnx import helper as H,numpy_helper as A
    k,n=w.shape
    inp=[H.make_tensor_value_info('x',I.UINT8,[None,k]),H.make_tensor_value_info('z',I.UINT8,[])]
    out=[H.make_tensor_value_info('y',I.INT32,[None,n])]
    op=H.make_node('MatMulInteger',['x','W','z','zero'],['y'])
    graph=H.make_graph([op],'compare',inp,out,[A.from_array(w,'W'),A.from_array(np.int8(0),'zero')])
    return session(H.make_model(graph,ir_version=9,opset_imports=[H.make_opsetid('',17)]).SerializeToString())
def rank_values(w,scale):
    pair=w[::2].astype(np.int32)+w[1::2]
    risk=abs(pair)>128
    idx,col=np.nonzero(risk)
    s=pair[idx,col]
    table=np.zeros((256,w.shape[1]),np.int32)
    for z in range(129,256):
        val=z*s
        table[z]=np.bincount(col,weights=np.clip(val,-32768,32767)-val,minlength=w.shape[1]).astype('i4')
    return table,dict(envelope=table.max(0).astype(float)*scale,
        unsafe=risk.sum(0),amplitude=np.abs(w.astype('i2')).max(0)*scale,
        absolute_pair=np.abs(pair).max(0)*scale,positive_pair=pair.max(0)*scale,
        negative_pair=-pair.min(0)*scale)
def record(w,sw):
    tab,pred=rank_values(w,sw)
    n=w.shape[1]
    obs={k:np.zeros(n) for k in ('rise','maximum','energy','gelu')}
    return dict(tab=tab,pred=pred,obs=obs,zero=np.zeros(n),energy=np.zeros(4),rows=0,events=0,exact=0,sat=0,
                mismatch=0,batches=0,z=[],raw=raw_model(w))
def update(state,sw,w,m,v,lib):
    x,z,sx,good,h=v
    n=w.shape[1];r=m.reshape(-1).astype(bool)
    assert len(r)==x.size//len(w)==h.size//n==good.size//n
    x=np.ascontiguousarray(x.reshape(len(r),-1)[r])
    g=good.reshape(len(r),n)[r]
    h=h.reshape(len(r),n)[r]
    d,events=manual(lib,x,w)
    z=int(z)
    observed=state['raw'].run(None,{'x':x,'z':np.array(z,dtype='u1')})[0]
    state['exact']+=int(np.count_nonzero(observed!=g))
    state['sat']+=int(np.count_nonzero(g+d!=observed))
    state['mismatch']+=int(np.count_nonzero(d))
    state['batches']+=1
    state['rows']+=len(g);state['events']+=events;state['z'].append(z)
    scale=sw.astype(float)*float(sx)
    off=state['tab'][z].astype(float)*scale
    state['zero']=np.maximum(state['zero'],off)
    q=state['obs']
    for start in range(0,len(x),120):
        r=slice(start,start+120)
        true=h[r].astype(float)
        drift=d[r].astype(float)*scale
        damaged=true+drift
        gap=damaged*ndtr(damaged)-true*ndtr(true)
        q['rise']=np.maximum(q['rise'],drift.max(0))
        q['maximum']=np.maximum(q['maximum'],abs(drift).max(0))
        q['energy']+=np.square(drift).sum(0)
        q['gelu']=np.maximum(q['gelu'],abs(gap).max(0))
        state['energy']+=np.asarray([np.square(drift).sum(),np.square(drift-off).sum(),abs(drift).sum(),abs(drift-off).sum()])

def metrics(pred,truth,n=16):
    key=np.argsort(-pred,kind='stable')
    cut=pred[key[n-1]]
    i=int(truth.argmax());t=float(truth[i])
    lo=int(sum(pred>pred[i]))+1;hi=int(sum(pred>=pred[i]))
    before=truth[pred>cut];tie=np.sort(truth[pred==cut])[::-1]
    fixed=before.max(initial=0)
    # Exact expected best order statistic for a uniform sample within the equality block.
    k=n-len(before);assert 0<k<=len(tie)
    running=1.;mean=0
    for j in range(len(tie)-k+1):
        p=k/(len(tie)-j);mean+=running*p*max(float(tie[j]),fixed);running*=1-p
        if running<1e-14:break
    return dict(order=int(np.flatnonzero(key==i)[0])+1,low=lo,high=hi,first=int(key[0]),truth=i,value=t,
              captured=None if not t else float(max(truth[key[:n]])/t),fair=None if not t else float(mean/t),
              chance=max(0,min(hi,n)-lo+1)/(hi-lo+1))
def finish(state):
    obs=state['obs'];q=state['pred'];q['current_zero']=state['zero']
    assert state['exact']==0 or state['sat']==0
    return dict(rows=state['rows'],events=state['events'],vs_exact=state['exact'],vs_avx2=state['sat'],
        changed=state['mismatch'],energies=state['energy'].tolist(),zero_points=state['z'],
        laws={key:{m:metrics(v,y) for m,v in q.items()} for key,y in obs.items()},
        evidence={k:sha(np.asarray(x,'<f8').tobytes()) for k,x in {**q,**obs}.items()})

def run(tag,lib,smoke=False):
    import onnxruntime as rt
    t=time.monotonic()
    blob,info,ids,bs=dataset() if tag=='minilm' else transfer(tag)
    template=o.load_model_from_string(blob)
    nodes={i for i,n,w in weights(template)}
    params=list(coefficients(template));del template
    assert params
    print(tag,'layers',len(params),'projections',len(nodes),'prepare',round(time.monotonic()-t,2),flush=True)
    from intsafe.doctor import inspect_model
    if tag=='rte_deberta':
        from intsafe.known_deberta import widen
        meta,full=widen(blob)
    else:
        meta,full=inspect_model(blob,True)
        if meta['converted_nodes']!=len(nodes):full=partial(blob,nodes)
    ref=session(full)
    model=o.load_model_from_string(full)
    del full
    kept={i:record(w,sw) for i,op,w,sw,names in params}
    exports=set(v.name for v in model.graph.output)
    for i,op,w,sw,names in params:
        for nm,tp in zip(names,(I.UINT8,I.UINT8,I.FLOAT,I.INT32,I.FLOAT)):
            if nm not in exports:
                model.graph.output.append(H.make_tensor_value_info(nm,tp,None))
                exports.add(nm)
    sess=session(model.SerializeToString());del model;gc.collect()
    chosen=np.rint(np.linspace(0,len(bs)-1,min(len(bs),16 if tag=='minilm' else 12))).astype(int)
    if smoke:chosen=chosen[:1]
    assert len(set(chosen))==len(chosen)
    row=dict(task=tag,host=cpu_meta(),version=rt.__version__,input_sha=sha(blob),tokens=info,names=[],indices=[],
             batches=list(map(int,chosen)),checks=[],layers=[],complete=False)
    offsets=np.cumsum([0]+[len(z['attention_mask']) for z in bs])
    for j in chosen:
        data=bs[j];flag=ref.run(None,data)[0]
        tensors=sess.run(None,data)
        assert flag.shape==tensors[0].shape
        row['indices'].extend(ids[offsets[j]:offsets[j+1]])
        row['checks'].append(dict(batch=int(j),change=int(np.count_nonzero(flag-tensors[0])),
            decisions=int(np.count_nonzero((flag>=0)!=(tensors[0]>=0))) if flag.shape[-1]==1 else
                int((np.argmax(flag,-1)!=np.argmax(tensors[0],-1)).sum()),
            maximum=float(np.max(np.abs(flag-tensors[0])))))
        values={z.name:v for z,v in zip(sess.get_outputs(),tensors)}
        for i,op,w,sw,names in params:
            update(kept[i],sw,w,data['attention_mask'],[values[n] for n in names],lib)
        print(tag,int(j),'of',len(bs),'elapsed',round(time.monotonic()-t,2),flush=True)
        del values,tensors
    for i,op,w,sw,names in params:
        r=finish(kept[i])
        row['layers'].append(dict(node=i,name=op,k=int(w.shape[0]),n=int(w.shape[1]),**r))
        u=r['laws']['rise']['envelope']
        print('layer',i,'rank',u['order'],'captures',u['captured'],'value',u['value'],flush=True)
    row['elapsed']=time.monotonic()-t
    row['complete']=not smoke
    return row
def main(out,*tags):
    root=Path(out);root.mkdir(exist_ok=True,parents=True)
    import tempfile
    with tempfile.TemporaryDirectory() as work:lib=compile_accumulator(Path(work))
    tiny=tags and tags[0]=='smoke'
    names=([tags[1]] if len(tags)>1 else ['minilm']) if tiny else (tags or TASKS)
    for name in names:
        try:report=run(name,lib,bool(tiny))
        except Exception as e:
            import traceback
            traceback.print_exc()
            if tiny:raise
            report=dict(task=name,complete=False,exception=type(e).__name__)
        persist(root/('cw-'+name+'.json.gz'),report)
        del report
        gc.collect()
if __name__=='__main__':main(*sys.argv[1:])
