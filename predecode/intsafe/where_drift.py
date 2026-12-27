"""Instrument the first few layers of the *optimized* ONNX graph.
The diagnostic emits only tensor names and numeric residuals.
"""
from intsafe.prefix import o,A,I,H,np,rewrite_window
from intsafe.decoder import (inputs,gc,sys,rt,Path,time,json,gzip)
from intsafe.ragged import ragged
from collections import Counter
import tempfile,re
def first(blob,n=4):
    m=o.load_model_from_string(blob)
    g=m.graph
    # Return exactly n transformer layers. The first hidden state entering n is the last result.
    end='/model/layers.%d/input_layernorm/Cast_output_0'%n
    outs=[x for x in g.output if x.name.startswith('present.') and int(x.name.split('.')[1])<n]
    targets={x.name for x in outs}|{end};nodes=[]
    for op in list(g.node)[::-1]:
        if any(s in targets for s in op.output):
            nodes.append(op);targets.update(op.input)
    outs.append(H.make_tensor_value_info(end,I.FLOAT,[1,None,None]))
    assert len(outs)==2*n+1 and any(end in t.output for t in nodes)
    del g.node[:];g.node.extend(nodes[::-1])
    del g.output[:];g.output.extend(outs)
    for group in [g.initializer,g.input]:
        use=[p for p in group if p.name in targets]
        del group[:];group.extend(use)
    del g.value_info[:]
    o.checker.check_model(m)
    return m.SerializeToString()
def start(code,disable=False,dest=None):
    opt=rt.SessionOptions()
    opt.execution_mode=rt.ExecutionMode.ORT_SEQUENTIAL
    opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
    opt.add_session_config_entry("session.x64quantprecision","1")
    if disable:opt.graph_optimization_level=rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    if dest:opt.optimized_model_filepath=str(dest)
    opt.log_severity_level=3
    return rt.InferenceSession(code,sess_options=opt,providers=['CPUExecutionProvider'])
def trace(code,disable=False):
    with tempfile.TemporaryDirectory() as td:
        dest=Path(td)/'optimized.onnx'
        net=start(code,disable=disable,dest=dest)
        m=o.load(dest)
    g=m.graph
    print(len(g.node),len(g.initializer),Counter(t.op_type for t in g.node))
    selected=[v.name for v in g.output]
    for i,op in enumerate(g.node):
        for s in op.output:
            if not s or s in selected:continue
            if s.startswith('/model/layers.') and s.endswith('_output_0') and any(t in s for t in ('MatMul','Mul','act_fn','Add','layernorm','Reshape_7','Softmax')):
                if op.op_type not in ('MatMul','Mul','Add','SimplifiedLayerNormalization','QuickGelu','Sigmoid','FusedMatMul','Softmax','Sqrt','Div','DynamicQuantizeMatMul','MatMulIntegerToFloat','Reshape','SkipSimplifiedLayerNormalization'):continue
                g.output.append(H.make_tensor_value_info(s,I.FLOAT,None));selected.append(s)
            if s.startswith('__da_') and s.endswith(('score','p','r')) and '.slot' in s:
                g.output.append(H.make_tensor_value_info(s,I.FLOAT,None));selected.append(s)
            if s.endswith('_quantized') and op.op_type in ('MatMulInteger','Sub'):
                g.output.append(H.make_tensor_value_info(s,I.INT32,None));selected.append(s)
    diag=start(m.SerializeToString(),True)
    return net,diag
def feed(net,C,ids,alt=None):
    p=next(iter(C.values())).shape[2]
    kv=dict(**C,input_ids=np.asarray([ids],'i8'),position_ids=np.asarray([range(p,p+len(ids))],'i8'),attention_mask=np.ones([1,p+len(ids)],'i8'))
    out=dict(zip([x.name for x in net.get_outputs()],net.run(None,kv)))
    if alt:
        for i,v in enumerate(alt.run(None,kv)):
            assert np.array_equal(v,out[alt.get_outputs()[i].name]),alt.get_outputs()[i].name
    return out,{k.replace('present.','past_key_values.'):v for k,v in out.items() if k.startswith('present.')}
def test(n=3,disable=0,mode='ragged',repeat=2):
    n=int(n);disable=int(disable)
    item,cfg,tok,items,blob=inputs('smol',32,int(repeat),'cache/cq')
    code=first(blob,n);del blob;gc.collect()
    print('pruned',len(code),flush=True)
    sl,serial=trace(code,disable)
    local,_=rewrite_window(code,8)
    if mode in ('ragged','aligned'):local,_=ragged(local,8,False,mode=='aligned')
    bl,block=trace(local,disable)
    src=json.loads(gzip.decompress(Path('data/czlocal/cz-smol.json.gz').read_bytes()))
    for num,(i,ids) in enumerate(items):
        r=src['runs'][num]
        assert i==r['document']
        y=[r['a']]+[s['token'] for s in r['serial'][:-1]]
        empty={q.name:np.empty([1,q.shape[1],0,q.shape[3]],'f4') for q in sl.get_inputs() if q.name.startswith('past_')}
        _,C=feed(sl,empty,ids[:32])
        u,K=feed(block,C,y,bl)
        results=[]
        for a in y:
            v,C=feed(serial,C,[a],sl);results.append(v)
        rows={}
        for name in results[0]:
            if name in u:
                if name.startswith('present.'):x=K[name.replace('present.','past_key_values.')];z=C[name.replace('present.','past_key_values.')]
                else:
                    t=results[0][name];x=u[name]
                    if t.ndim<2 or x.shape[-2]!=8 or t.shape[-2]!=1:continue
                    z=np.concatenate([v[name] for v in results],axis=-2)
                    if z.shape!=x.shape:continue
                err=np.abs(x-z)
                if err.max()>0:
                    cnt=[np.count_nonzero(err.take(j,axis=-2)) for j in range(err.shape[-2])]
                    rows[name]=int(sum(cnt)),float(err.max()),list(map(int,cnt[-8:]))
        print('document',i,'common',len(set(u)&set(v)),len(rows),'different',flush=True)
        for k,r in rows.items():print(k,*r)
if __name__=='__main__':test(*sys.argv[1:])
