#!/usr/bin/env python3
"""Offline ONNX U8/S8 numerical audit and conservative unsigned re-encoding.
Does not execute the supplied graph. Runtime probes are self-contained toy graphs only.
Usage: python doctor.py --probe
       python doctor.py input.onnx --probe --write-u8 new.onnx
"""
import sys,argparse,hashlib,json,math,os
from pathlib import Path
import numpy as np
import onnx as o
from onnx import helper as H,numpy_helper as A,TensorProto as I
from collections import Counter
def sha(x):return hashlib.sha256(x).hexdigest()
def probe():
    """Exercise the current CPU provider with both signs and zero points.
    A clean probe is specific to these shapes, ISA, optimizer settings and backend.
    """
    import onnxruntime as rt
    def graph(w,wide):
        k,n=w.shape
        def put(a,name):return A.from_array(np.asarray(a),name)
        arr=(w.astype('i2')+128).astype('u1') if wide else w
        off=np.full(n,128 if wide else 0,dtype=arr.dtype)
        nodes=[H.make_node('MatMulInteger',['x','b','z','zero'],['r'])]
        g=H.make_graph(nodes,'probe',[H.make_tensor_value_info('x',I.UINT8,[None,k])],
                   [H.make_tensor_value_info('r',I.INT32,[None,n])],
                   initializer=[put(arr,'b'),put(off,'zero'),put(np.uint8(137),'z')])
        model=H.make_model(g,ir_version=9,opset_imports=[H.make_opsetid('',17)])
        o.checker.check_model(model)
        return model.SerializeToString()
    out=[]
    for k,n in [(4,8),(128,32),(768,768)]:
        rng=np.random.default_rng(95476)
        w=rng.integers(-128,128,(k,n),dtype='i1')
        w[:,0]=127;w[:,1]=-128
        x=rng.integers(0,256,(17,k),dtype='u1')
        x[0]=255;x[1]=0;x[2]=137;x[3]=127
        exact=(x.astype('i4')-137)@w.astype('i4')
        for label in ('ordinary','flag','unsigned','no_optimizer_flag'):
            opts=rt.SessionOptions()
            opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
            if 'flag' in label:opts.add_session_config_entry('session.x64quantprecision','1')
            if label=='no_optimizer_flag':opts.graph_optimization_level=rt.GraphOptimizationLevel.ORT_DISABLE_ALL
            session=rt.InferenceSession(graph(w,label=='unsigned'),sess_options=opts,providers=['CPUExecutionProvider'])
            result=session.run(None,{'x':x})[0]
            dif=np.abs(exact.astype('i8')-result)
            out.append(dict(mode=label,k=k,n=n,cells=int(dif.size),wrong=int((dif!=0).sum()),
                            maximum=int(dif.max()),example=int(result[0,0]),expected=int(exact[0,0])))
    return dict(onnxruntime=rt.__version__,provider='CPUExecutionProvider',tests=out)
def external(model):
    # Reject models with external tensors; never dereference file names inside an ONNX file.
    from onnx.external_data_helper import uses_external_data
    values=list(model.graph.initializer)
    for n in model.graph.node:
        for a in n.attribute:
            if a.type==o.AttributeProto.TENSOR:values.append(a.t)
            if a.type==o.AttributeProto.TENSORS:values.extend(a.tensors)
            if a.type in (o.AttributeProto.GRAPH,o.AttributeProto.GRAPHS,o.AttributeProto.SPARSE_TENSOR,
                          o.AttributeProto.SPARSE_TENSORS):return True
    return (len(model.graph.sparse_initializer)>0 or len(model.training_info)>0 or len(model.functions)>0 or
            any(uses_external_data(v) or len(v.external_data) for v in values))
def inspect_model(blob,write=False):
    model=o.load_model_from_string(blob)
    if external(model):
        raise ValueError('Only single-file, flat, dense inference graphs are supported')
    o.checker.check_model(model)
    g=model.graph
    init={p.name:p for p in g.initializer}
    vals={p.name:p.type.tensor_type.elem_type for p in [*g.input,*g.output,*g.value_info] if p.type.HasField('tensor_type')}
    for op in g.node:
        if op.op_type=='DynamicQuantizeLinear' and op.domain in ('','ai.onnx'):
            vals[op.output[0]]=I.UINT8
            if len(op.output)>2:vals[op.output[2]]=I.UINT8
    for name,p in init.items():vals[name]=p.data_type
    candidates=[]
    skip=Counter();retire=set();edits=[]
    declared={p.name for p in g.input}
    used=set(init)|set(vals)|{s for op in g.node for s in [*op.input,*op.output]}
    def unique(key):
        while key in used:key+='_'
        used.add(key);return key
    for i,op in enumerate(g.node):
        if op.op_type!='MatMulInteger':continue
        if op.domain not in ('','ai.onnx'):
            skip['custom_domain']+=1;continue
        x,b=op.input[:2]
        if b not in init:
            skip['dynamic_or_noninitializer_weights']+=1;continue
        if init[b].data_type!=I.INT8:
            skip['other_weight_type']+=1;continue
        if vals.get(x)!=I.UINT8:
            skip['activation_not_provably_U8']+=1;continue
        if any(s in declared for s in op.input[1::2]):
            skip['runtime_override']+=1;continue
        z=op.input[3] if len(op.input)>3 else ''
        if z and (z not in init or vals[z]!=I.INT8 or np.any(A.to_array(init[z])!=0)):
            skip['nonzero_or_dynamic_weight_offset']+=1;continue
        w=A.to_array(init[b])
        if w.ndim!=2 or not w.size or w.shape[0]>16384:
            skip['shape_or_accumulator']+=1;continue
        k,n=w.shape
        tot=k//2
        s=w[0:2*tot:2].astype('i2')+w[1:2*tot:2]
        bad=abs(s)>128
        risk=int(bad.sum())
        entry=dict(node=i,rows=k,columns=n,adjacent_pairs=tot*n,unsafe_pairs=risk,
                  possible_outputs=int(bad.any(0).sum()),maximum_pair_sum=int(abs(s).max(initial=0)))
        if risk:
            pair,col=np.unravel_index(abs(s).argmax(),s.shape)
            a=int(w[2*pair,col]);c=int(w[2*pair+1,col]);raw=255*(a+c)
            entry['witness']=dict(row=int(2*pair),column=int(col),weights=[a,c],bytes=[255,255],
                                  raw=raw,saturated=max(-32768,min(32767,raw)))
        candidates.append(entry)
        if not write:continue
        name=unique('__doctor_w_'+str(i));off=unique('__doctor_z_'+str(i))
        wu=(w.astype('i2')+128).astype('u1');zu=np.full(n,128,'u1')
        if not np.array_equal(wu.astype('i2')-zu.astype('i2'),w):raise ValueError('coefficient invariant')
        g.initializer.extend([A.from_array(wu,name),A.from_array(zu,off)])
        op.input[1]=name
        if len(op.input)==2:op.input.append('')
        if len(op.input)==3:op.input.append(off)
        else:op.input[3]=off
        retire.add(b)
        if z:retire.add(z)
        edits.append((i,b,name,off))

    doc=dict(source_sha256=sha(blob),source_bytes=len(blob),eligible=len(candidates),
             unsafe_matrices=sum(a['unsafe_pairs']>0 for a in candidates),
             unsafe_pairs=sum(a['unsafe_pairs'] for a in candidates),
             total_pairs=sum(a['adjacent_pairs'] for a in candidates),
             skipped_MatMulInteger=dict(skip),entries=candidates,
             scope='Static symmetric S8 constant matrices with U8 inputs. Pair risk assumes adjacent reduction lanes. No claim about actual activation reachability or other graph operators.')
    if not write:return doc,None
    if not edits:raise ValueError('No supported S8 projections. No file produced.')
    live={s for n in g.node for s in n.input}|{x.name for x in g.output}|declared
    for a in g.quantization_annotation:
        live.add(a.tensor_name)
        for p in a.quant_parameter_tensor_names:live.add(p.value)
    unused=retire-live
    kept=[p for p in g.initializer if p.name not in unused]
    del g.initializer[:];g.initializer.extend(kept)
    remove=[p for p in g.value_info if p.name not in unused]
    del g.value_info[:];g.value_info.extend(remove)
    o.checker.check_model(model)
    result=model.SerializeToString()
    # Read back serialized coefficients, not just temporary int16 arithmetic.
    check=o.load_model_from_string(result)
    after={a.name:a for a in check.graph.initializer}
    verified=0
    for i,old,wide,zero in edits:
        op=check.graph.node[i]
        if op.input[1]!=wide or op.input[3]!=zero:raise ValueError('edge mismatch')
        w=A.to_array(after[wide]);z=A.to_array(after[zero])
        if not np.array_equal(w.astype('i2')-z.astype('i2'),A.to_array(init[old])):raise ValueError('coefficient read-back')
        verified+=w.size
    doc.update(converted_nodes=len(edits),verified_coefficients=verified,output_bytes=len(result),output_sha256=sha(result))
    return doc,result
def exclusive(path,body):
    """Use an atomic create-only link on a single volume. Never replace a file or symlink."""
    import tempfile
    path=Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.onnx-check-') as f:
        f.write(body);f.flush();os.fsync(f.fileno())
        os.link(f.name,path)
def main(argv=None):
    cmd=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cmd.add_argument('source',nargs='?',type=Path)
    cmd.add_argument('--probe',action='store_true',help='Run only locally generated integer dot products on this CPU provider')
    cmd.add_argument('--write-u8',type=Path,help='Save a new unsigned-encoded copy. Existing paths are rejected')
    cmd.add_argument('--summary',action='store_true',help='Omit per-node details')
    opt=cmd.parse_args(argv)
    if not opt.source and not opt.probe:cmd.error('provide an ONNX file or use --probe')
    if opt.write_u8 and not opt.source:cmd.error('provide the input model')
    if opt.write_u8 and os.path.lexists(opt.write_u8):cmd.error('output already exists, choose another name')
    doc={}
    if opt.probe:doc['probe']=probe()
    if opt.source:
        info,result=inspect_model(opt.source.read_bytes(),opt.write_u8 is not None)
        if opt.summary:del info['entries']
        if result is not None:exclusive(opt.write_u8,result)
        doc['model']=info
    print(json.dumps(doc,ensure_ascii=True,indent=2,allow_nan=False))
if __name__=='__main__':main()
