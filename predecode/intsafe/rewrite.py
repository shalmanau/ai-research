"""Static ONNX graph re-layout for U8 activations by symmetric signed INT8 weights.

Only two-dimensional *constant* MatMulInteger weights with zero weight zero point
are covered. Dynamic attention products and all floating-point layers are left unchanged.
The certificate is conditional on adjacent reduction pairs in the target kernel.
"""
import numpy as np,onnx as o
from onnx import helper as H,numpy_helper as A
from intsafe.packing import matrix,pack,violations,weights
from pathlib import Path
import time,hashlib
from collections import Counter

def sha(b):
    return hashlib.sha256(b).hexdigest()
def shards(w,block,lib):
    return pack(w,block if block>0 else None,lib,pad=4)

def rewrite(blob,mode='safe',block=256,lib=None,layout_cache=None,seed=901773):
    """Modes safe, random, identity, widen. The latter is a known unsigned encoding baseline."""
    if mode not in ('safe','random','identity','widen'):raise ValueError('unknown transform')
    if block<0:raise ValueError('negative output width')
    before=time.monotonic()
    net=o.load_model_from_string(blob)
    g=net.graph
    protected={i:w for i,_,w in weights(net)}
    if not protected:raise ValueError('no eligible weights')
    allnodes=list(g.node)
    seen=set()
    for node in allnodes:seen.update(node.input);seen.update(node.output)
    seen.update(z.name for z in g.initializer)
    seen.update(z.name for z in g.input)
    seen.update(z.name for z in g.output)
    graph_inputs=set(z.name for z in g.input)
    prefix='__safe16_'
    if any(v.startswith(prefix) for v in seen):raise ValueError('collision with destination namespace')
    consumers=Counter(v for nd in allnodes for v in nd.input)
    old=set()
    output=[]
    rows=[]
    for no,op in enumerate(allnodes):
        if no not in protected:
            output.append(op)
            continue
        w=protected[no];k,n=w.shape
        # The transformation does not support a runtime-overridable initializer.
        if any(s in graph_inputs for s in op.input[1::2]):raise ValueError('overridable weight')
        if len(op.input)<3 or not op.input[2]:raise ValueError('expected an explicit activation offset')
        if op.domain not in ('','ai.onnx'):raise ValueError('unsupported custom product')
        assert w.dtype==np.int8
        ident=sha(w.tobytes())
        p=prefix+str(no)+'_'
        def const(name,value):
            a=p+name
            g.initializer.append(A.from_array(np.ascontiguousarray(value),name=a))
            return a
        for nm in op.input[1::2]:
            if nm and consumers[nm]==1:old.add(nm)
        if mode=='widen':
            b=const('wu',(w.astype(np.int16)+128).astype(np.uint8))
            z=const('zu',np.full(n,128,dtype=np.uint8))
            output.append(H.make_node('MatMulInteger',[op.input[0],b,op.input[2],z],list(op.output),name=p+'u8'))
            rows.append(dict(node=no,k=k,n=n,before=sum(violations(w)),after=None,count=1,added=0))
            continue
        key=(no,k,n,block,ident)
        if layout_cache is not None and key in layout_cache:parts=layout_cache[key]
        else:
            parts=shards(w,block,lib)
            if layout_cache is not None:layout_cache[key]=parts
        outputs=[]
        vol=bad=0;prev=0;h=hashlib.sha256()
        for start,end,idx in parts:
            assert start==prev and start<end<=n
            prev=end
            if mode=='random':
                order=np.random.default_rng(seed+no*19_321+start).permutation(k)
                idx=np.where(idx>=0,order[idx],-1)
            if mode=='identity':
                idx=np.pad(np.arange(k),(0,len(idx)-k),constant_values=-1)
            assert np.array_equal(np.sort(idx[idx>=0]),np.arange(k))
            z=matrix(w[:,start:end],idx)
            bad+=sum(violations(z));vol+=z.size
            if mode=='safe':assert bad==0
            h.update(np.asarray(idx,dtype='<i8').tobytes())
            # The padded row has coefficient zero in all outputs. Its activation can be arbitrary.
            t=str(start)
            chosen=const('idx'+t,np.where(idx>=0,idx,0).astype(np.int64))
            b=const('w'+t,z)
            offset=const('zp'+t,np.zeros(end-start,dtype=np.int8))
            a=p+'a'+t;result=p+'y'+t if len(parts)>1 else op.output[0]
            output.append(H.make_node('Gather',[op.input[0],chosen],[a],axis=-1,name=p+'pick'+t))
            output.append(H.make_node('MatMulInteger',[a,b,op.input[2],offset],[result],name=p+'dot'+t))
            outputs.append(result)
        assert prev==n
        if len(outputs)>1:
            output.append(H.make_node('Concat',outputs,list(op.output),axis=-1,name=p+'join'))
        rows.append(dict(node=no,k=k,n=n,before=sum(violations(w)),after=bad,count=len(parts),added=vol-w.size,layout=h.hexdigest()))
    del g.node[:];g.node.extend(output)
    old-=set(q.name for q in g.output)
    keep=[z for z in g.initializer if z.name not in old]
    del g.initializer[:];g.initializer.extend(keep)
    o.checker.check_model(net)
    file=net.SerializeToString()
    meta=dict(mode=mode,block=block,input_sha=sha(blob),output_sha=sha(file),bytes=len(file),
              first_bytes=len(blob),seconds=time.monotonic()-before,original=sum(r['k']*r['n'] for r in rows),
              added=sum(r['added'] for r in rows),before=sum(r['before'] for r in rows),
              after=None if mode=='widen' else sum(r['after'] for r in rows),matrices=len(rows),
              products=sum(x['count'] for x in rows),summary=rows)
    return file,meta
def report(blob,dest,mode='safe',block=256):
    import json
    dst=Path(dest)
    if dst.exists() or dst.with_suffix('.audit.json').exists():raise FileExistsError('refusing to overwrite an existing export')
    out,m=rewrite(blob,mode,block)
    dst.write_bytes(out)
    dst.with_suffix('.audit.json').write_text(json.dumps(m,indent=2,sort_keys=True)+'\n')
    print({k:v for k,v in m.items() if k!='summary'})
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('output')
    p.add_argument('--mode',choices=('safe','identity','random','widen'),default='safe')
    p.add_argument('--block',type=int,default=256)
    args=p.parse_args()
    report(Path(args.source).read_bytes(),args.output,args.mode,args.block)
