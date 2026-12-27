"""Fixed-window QuantizeLinear surgery for token-wise ONNX decoder verification.
Supports statically signed MatMulInteger with symmetric weights and per-tensor
DynamicQuantizeLinear activation producers, one sequence. No domain-specific ops.
"""
import numpy as np
import onnx as o
from onnx import helper as H,numpy_helper as A,TensorProto as I
from collections import Counter,defaultdict

def rewrite_window(blob,window,split=True,scope=None):
    """Build the verification graph for a single example with a fixed token count.
    scope is an optional set of DQL indices (0-based) to give local scales to.
    All other projections use the same zero transfer, preserving global calibration.
    """
    if not 1<=window<=64:raise ValueError('window must be in [1,64]')
    from onnx.external_data_helper import uses_external_data
    m=o.load_model_from_string(blob)
    opset=next(q.version for q in m.opset_import if q.domain=='')
    if not 13<=opset<=24:raise ValueError('opset')
    g=m.graph
    init={p.name:p for p in g.initializer}
    if any(uses_external_data(q) or len(q.external_data) for q in init.values()):raise ValueError('external')
    if g.sparse_initializer or m.functions or m.training_info:raise ValueError('flat dense graph required')
    inp={p.name for p in g.input}
    if 'input_ids' not in inp:raise ValueError('expected a decoder')
    used=inp|set(init)|{s for op in g.node for s in [*op.input,*op.output]}
    prefix='__cz.'
    while any(s.startswith(prefix) for s in used):prefix+='_'
    if any(a.type in (o.AttributeProto.GRAPH,o.AttributeProto.GRAPHS)
           for q in g.node for a in q.attribute):raise ValueError('subgraphs')
    new=[];done=set();parents={};mats=0;cal=0;local=0;hist=Counter()
    child=defaultdict(list)
    for op in g.node:
        for i,k in enumerate(op.input):child[k].append((op.op_type,i))
    def const(name,b):
        g.initializer.append(A.from_array(np.asarray(b),prefix+name));return prefix+name
    def add(op,args,outputs,**kw):
        new.append(H.make_node(op,args,outputs,name=prefix+'o'+str(len(new)),**kw))
    def cast(src,dst,dtype):add('Cast',[src],[dst],to=dtype)
    zero=const('origin',np.uint8(0))
    one=const('axes',np.array([0,1],np.int64))
    lengths=const('blocks',np.ones(window,dtype='i8'))
    for i,op in enumerate(g.node):
        if op.op_type=='DynamicQuantizeLinear' and not op.domain:
            q,s,z=op.output;p=prefix+str(i)+'.'
            if not child[q] or any(t!=('MatMulInteger',0) for t in child[q]) or any(t!=('MatMulInteger',2) for t in child[z]):
                raise ValueError('unsupported activation use '+op.name)
            if any(k[0]!='Mul' for k in child[s]):raise ValueError('scale consumer')
            if any(t.name in {q,s,z} for t in g.output):raise ValueError('exported dynamic scale')
            j=cal;cal+=1
            if split and (scope is None or j in scope):
                local+=1
                parts=[p+'x.'+str(t) for t in range(window)]
                add('Split',[op.input[0],lengths],parts,axis=-2)
                qs=[];ss=[];zs=[]
                for t,src in enumerate(parts):
                    stem=p+'slot.'+str(t)+'.'
                    q0=stem+'q';s0=stem+'s';z0=stem+'z'
                    add('DynamicQuantizeLinear',[src],[q0,s0,z0])
                    add('Unsqueeze',[s0,one],[s0+'.m'])
                    add('Unsqueeze',[z0,one],[z0+'.m'])
                    qs.append(q0);ss.append(s0+'.m');zs.append(z0+'.m')
                add('Concat',qs,[q],axis=-2)
                add('Concat',ss,[s],axis=0)
                add('Concat',zs,[z],axis=0)
                done.update([s,z])
            else:new.append(op)
            cast(z,p+'i',I.INT32)
            parents[q]=(z,p+'i')
        elif op.op_type=='MatMulInteger' and not op.domain and op.input[0] in parents:
            x,b,z=op.input[:3];zb=op.input[3] if len(op.input)>3 else ''
            if parents[x][0]!=z or b not in init or b in inp:raise ValueError('weight')
            if zb and (zb not in init or zb in inp):raise ValueError('dynamic offset')
            w=A.to_array(init[b])
            if w.dtype!='i1' or w.ndim!=2 or w.shape[0]>16384 or (zb and np.any(A.to_array(init[zb])!=0)):
                raise ValueError('symmetric int8 static weights required')
            p=prefix+str(i)+'.'
            args=list(op.input);args[2]=zero
            s=const('w.'+str(i),w.sum(0,dtype=np.int32))
            add('MatMulInteger',args,[p+'raw'])
            add('Mul',[parents[x][1],s],[p+'offset'])
            add('Sub',[p+'raw',p+'offset'],list(op.output))
            mats+=1;hist[str(w.shape)]+=1
        else:new.append(op)
    if not mats or not cal or mats!=sum(1 for op in g.node if op.op_type=='MatMulInteger'):
        raise ValueError('unsupported integer matrix topology')
    del g.node[:];g.node.extend(new)
    # Intermediate scale shapes change, including the output of the scale product.
    del g.value_info[:]
    if not local:
        retained=[p for p in g.initializer if p.name not in (one,lengths)]
        del g.initializer[:];g.initializer.extend(retained)
    o.checker.check_model(m)
    code=m.SerializeToString()
    return code,dict(matmuls=mats,quantizers=cal,local=local,window=window,bytes=len(code),matrix_shapes=dict(hist))
