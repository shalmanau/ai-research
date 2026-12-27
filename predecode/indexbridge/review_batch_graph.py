"""DL graph audit with taints for the eight clients instead of the token axis.

No ORT invocation, no inference, no downloads. See review_dependency.py.
"""
from pathlib import Path
import ast,json,gzip,hashlib,sys,resource,time
from collections import Counter
import review_dependency as dep
from review_dependency import T,static,prop,CACHE,META,o,np,math
from intsafe.prefix import rewrite_window,H,A
sys.dont_write_bytecode=True
B=8
BITS=(1<<np.arange(B,dtype='u1'))
EXPECTED=dict(smol='463c265d8d3e756fdeefdaf7a43f1eab1b2a9175d60327b53e5118102da445e5',
              qwen='393d1a84a659744b50a084d6fae30ba776644f40d602e18b215ffc9de68cae7e')
# Read only the transformation definition. Avoid importing the inference engine.
path=Path('../intsafe/batch.py')
body=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='clients']
assert len(body)==1
exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'))


def analyze(tag,label,raw,hist,N):
    g=raw.graph
    assert len(raw.opset_import)==1 and raw.opset_import[0].version==14
    b=(CACHE/(tag+'-config.json')).read_bytes()
    assert hashlib.sha256(b).hexdigest()==META[tag]['files']['config.json'][2]
    cfg=json.loads(b);nhead=cfg['num_key_value_heads']
    d=cfg['hidden_size']//cfg['num_attention_heads']
    V=cfg['vocab_size'];nh=cfg['num_hidden_layers']*2
    state={}
    for t in g.initializer:
        if math.prod(t.dims)<=256 and t.data_type in (dep.TYPE.INT32,dep.TYPE.INT64,dep.TYPE.BOOL):
            state[t.name]=T.c(o.numpy_helper.to_array(t))
        else:state[t.name]=T(static(tuple(t.dims)))
    past=(B,nhead,hist,d)
    shapes=dict(input_ids=(B,N),attention_mask=(B,hist+N),position_ids=(B,N))
    for t in g.input:
        assert t.name not in state
        shape=shapes.get(t.name,past)
        ds=t.type.tensor_type.shape.dim
        assert len(ds)==len(shape) and all(not x.HasField('dim_value') or x.dim_value==n for x,n in zip(ds,shape))
        if t.name=='input_ids':state[t.name]=T(np.broadcast_to(BITS[:,None],shape))
        elif t.name.startswith('past_key_values.'):state[t.name]=T(np.broadcast_to(BITS[:,None,None,None],past))
        else:
            assert t.name in shapes
            state[t.name]=T(static(shape))
    output_names={z.name for z in g.output}
    count=Counter(v for op in g.node for v in op.input)
    used=Counter();scale=Counter();origin=None;expanded=joined=0
    for i,op in enumerate(g.node):
        assert all(op.input)
        x=[state[v] for v in op.input]
        if op.output[0].startswith('present.'):
            assert op.op_type=='Concat' and len(x)==2 and len(op.output)==1
            assert op.input[0]==op.output[0].replace('present.','past_key_values.')
            assert {a.name:o.helper.get_attribute_value(a) for a in op.attribute} in ({'axis':2},{'axis':-2})
            assert x[0].a.shape==past and x[1].a.shape==(B,nhead,N,d)
            used['prefix_append']+=1
        try:
            if op.op_type=='Slice' and len(x)==4:x.append(T.c(np.ones_like(x[-1].fixed())))
            if label=='conditioned' and op.op_type=='DynamicQuantizeLinear':
                # Given every realized global scale and zero point, each
                # element's byte depends only on its own activation.
                y=[T(x[0].a),T(static()),T(static())]
            else:y=prop(op,x)
        except Exception:
            print(tag,label,i,op.name,op.op_type,[v.a.shape for v in x],flush=True);raise
        used[op.op_type]+=1
        if isinstance(y,T):y=[y]
        assert len(y)==len(op.output)
        if op.op_type=='DynamicQuantizeLinear':
            assert x[0].a.shape[:2]==((B if label in ('base','conditioned') else 1),N)
            assert y[1].a.shape==y[2].a.shape==()
            if origin is None:origin=int(y[1].a)
            scale[int(y[1].a)]+=1
        if op.name.startswith('__cz.') and op.op_type=='Concat':
            attr={v.name:o.helper.get_attribute_value(v) for v in op.attribute}
            assert attr['axis']==0 and len(op.input)==B and y[0].a.shape[0]==B
            if y[0].a.shape==(B,1,1):
                joined+=1
                if label=='fixed':assert np.array_equal(y[0].a.reshape(B),BITS)
            if label=='fixed':
                z=np.bitwise_or.reduce(y[0].a.reshape(B,-1),axis=1)
                assert np.array_equal(z,BITS)
        if op.name.startswith('__cz.') and op.op_type=='Unsqueeze':
            assert y[0].a.shape==(1,1,1);expanded+=1
        for k,r in zip(op.output,y):
            assert k not in state
            state[k]=r
        for v in op.input:
            count[v]-=1
            if count[v]==0 and v not in output_names:state.pop(v)
    assert 'logits' in output_names and len(output_names)==1+nh and used['prefix_append']==nh
    y=state['logits'].a
    assert y.shape==(B,N,V)
    logits=np.bitwise_or.reduce(y,axis=(1,2))
    kv=[]
    for name in sorted(output_names-{'logits'}):
        arr=state[name].a
        assert arr.shape==(B,nhead,hist+N,d)
        assert np.all(arr[:,:,:hist,:]==BITS[:,None,None,None])
        kv.append(np.bitwise_or.reduce(arr[:,:,hist:,:],axis=(1,2,3)))
    kv=np.asarray(kv)
    cross_logits=int(np.unpackbits(logits&~BITS).sum())
    cross_cache=int(np.unpackbits(kv&~BITS).sum())
    if label=='fixed':
        assert np.array_equal(logits,BITS) and np.all(kv==BITS)
        assert set(scale)==set(map(int,BITS)) and len(set(scale.values()))==1
        assert expanded==2*sum(scale.values()) and joined*B==expanded
    elif label=='base':
        assert np.all(logits==255) and np.all(kv==255) and set(scale)=={255}
    elif label=='conditioned':
        assert np.array_equal(logits,BITS) and np.all(kv==BITS)
        assert set(scale)=={0}
    else:assert cross_logits and cross_cache
    return dict(nodes=len(g.node),positions=N,logits=logits.tolist(),kv_masks=dict(Counter(str(row.tolist()) for row in kv)),
                cache_tensors=nh,scale_origin=dict(scale),joins_of_scalars=joined,
                cross_logit_edges=cross_logits,cross_kv_edges=cross_cache,
                first_quantizer_mask=origin,quantizers=used['DynamicQuantizeLinear'],matmuls=used['MatMulInteger'])


def test(tag):
    data=json.load(gzip.open('../data/dllocal/dl-'+tag+'.json.gz'))
    assert data['model']==META[tag] and data['group']==B
    with dep.source(tag) as (blob,fingerprint):
        fixed,meta=clients(blob,B)
        sig=fingerprint(fixed)
        assert sig==EXPECTED[tag]==data['aligned']
        assert all(meta[k]==v for k,v in data['transform'].items() if k!='bytes')
    models={k:o.load_model_from_string(v) for k,v in [('base',blob),('fixed',fixed),('swap',fixed)]}
    models['conditioned']=models['base']
    swap=next(op for op in models['swap'].graph.node if op.op_type=='Concat' and op.name.startswith('__cz.') and op.input[0].endswith('s.m'))
    swap.input[0],swap.input[1]=swap.input[1],swap.input[0]
    o.checker.check_model(models['swap'])
    out=dict(tag=tag,hash=sig,original=META[tag]['files']['onnx/model_int8.onnx'][2],
             onnx=o.__version__,ordinal=swap.name)
    for k,m in models.items():
        out[k]={}
        for h,n,key in [(0,32,'prefill'),(32,1,'decode')]:
            rec=analyze(tag,k,m,h,n)
            print(tag,k,key,rec['logits'],rec['cross_logit_edges'],rec['cross_kv_edges'],flush=True)
            out[k][key]=rec
    shapes=[32]
    for h in range(33,31+data['limit']):
        rec=analyze(tag,'fixed',models['fixed'],h,1)
        assert rec==out['fixed']['decode']
        frozen=analyze(tag,'conditioned',models['base'],h,1)
        assert frozen==out['conditioned']['decode']
        shapes.append(h)
    out['decode_histories']=shapes
    print(tag,len(shapes),'decoding shapes, peak KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    Path('review_batch_'+tag+'.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    for tag in sys.argv[1:] or ['smol','qwen']:test(tag)
