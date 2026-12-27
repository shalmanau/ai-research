"""Static token-origin proof for one exact ONNX verifier graph.

No model inference. This code never instantiates ORT. The intervention builders
are imported only to regenerate the graph whose hash is recorded in DC.
Large initializer payloads are streamed into the digest to bound memory.
Run in indexbridge with PYTHONDONTWRITEBYTECODE=1.
"""
import sys
sys.dont_write_bytecode=True
from review_frontier import META,CACHE,fields,varint
from pathlib import Path
import contextlib,hashlib,gzip,json,mmap,math
from collections import Counter
import numpy as np
import onnx as o
sys.path.insert(0,str(Path('..').resolve()))
from intsafe.prefix import rewrite_window
from intsafe.ragged import ragged

N=8
H=32
TYPE=o.TensorProto
MATRIX_LIMIT=65536


def vint(n):
    out=[]
    while n>127:out.append((n&127)|128);n>>=7
    return bytes(out+[n])


def replace(raw,parts):
    pos=0
    for i,j,z in sorted(parts):
        sz=vint(j-i)
        assert i>=pos+len(sz) and raw[i-len(sz):i]==sz
        yield raw[pos:i-len(sz)]
        length=sum(len(b) for b in z)
        yield vint(length)
        yield from z
        pos=j
    yield raw[pos:]


def segment(raw,number):
    a=[(i,j) for n,i,j in fields(raw,0,len(raw)) if n==number]
    assert len(a)==1
    return a[0]


def name(t):
    i,j=segment(t,8)
    return bytes(t[i:j]).decode()


def modify(model,fn):
    i,j=segment(model,7)
    graph=model[i:j]
    patches=[]
    for number,l,r in fields(graph,0,len(graph)):
        if number!=5:continue
        old=graph[l:r];new=fn(old)
        if new is not None:patches.append((l,r,new))
    return list(replace(model,[(i,j,list(replace(graph,patches)))]))


@contextlib.contextmanager
def source(tag='smol'):
    model=CACHE/(tag+'-model_int8.onnx')
    _,size,digest=META[tag]['files']['onnx/model_int8.onnx']
    with model.open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        # Keep the resident set small even when a large tensor is contiguous.
        def feed(h,buf):
            stride=4<<20
            for off in range(0,len(buf),stride):
                h.update(buf[off:off+stride])
                if len(buf)>=MATRIX_LIMIT:data.madvise(mmap.MADV_DONTNEED)
        h=hashlib.sha256()
        feed(h,memoryview(data))
        assert len(data)==size and h.hexdigest()==digest
        large={}
        def reduce(t):
            if len(t)<MATRIX_LIMIT:return
            a,b=segment(t,9)
            assert b-a>=MATRIX_LIMIT
            short=b''.join(replace(t,[(a,b,[b'\0'])]))
            key=name(t)
            assert key not in large
            large[key]=(t,short,a,b)
            return [short]
        original=o.numpy_helper.to_array
        def read(t,*args,**kwargs):
            if t.name not in large:return original(t,*args,**kwargs)
            source_view,short,a,b=large[t.name]
            assert t.SerializeToString()==short
            assert t.data_type in (TYPE.INT8,TYPE.UINT8) and math.prod(t.dims)==b-a
            # The builders only need the small signed projection weights.
            # Never materialize the token embedding or a large float table.
            assert b-a<=(5<<20)
            raw=bytes(source_view[a:b])
            data.madvise(mmap.MADV_DONTNEED)
            return np.frombuffer(raw,'i1' if t.data_type==TYPE.INT8 else 'u1').reshape(t.dims)
        def restore(blob):
            found=set()
            def recover(t):
                key=name(t)
                if key not in large:return
                old,short,_,_=large[key]
                assert bytes(t)==short and key not in found
                found.add(key)
                return [old]
            h=hashlib.sha256()
            for chunk in modify(memoryview(blob),recover):feed(h,chunk)
            assert found==set(large)
            return h.hexdigest()
        compact=b''.join(modify(memoryview(data),reduce))
        assert restore(compact)==digest
        assert len(large)=={'smol':211,'medium':225,'qwen':171}[tag]
        o.numpy_helper.to_array=read
        try:yield compact,restore
        finally:
            o.numpy_helper.to_array=original
            large.clear()


def gen():
    d=json.loads(gzip.decompress(Path('../data/dclocal/dc-smol.json.gz').read_bytes()))
    assert d['model']==META['smol'] and d['tag']=='smol' and d['flag']
    setup=d['setup']
    assert setup['window']==N and setup['heads']==1
    with source() as (blob,fingerprint):
        yield 'base',blob,fingerprint(blob)
        local,m=rewrite_window(blob,N)
        for k in ('matmuls','quantizers','local','window','matrix_shapes'):assert m[k]==setup[k]
        local_id=fingerprint(local)
        z=json.loads(gzip.decompress(Path('../data/czlocal/cz-smol.json.gz').read_bytes()))
        assert local_id==z['setup'][str(N)]['hash']
        yield 'local',local,local_id
        da=json.loads(gzip.decompress(Path('../data/dalocal/da-smol.json.gz').read_bytes()))
        for aligned in (False,True):
            expected=setup if aligned else da['setup']
            b,meta=ragged(local,N,bool(expected['heads']),aligned)
            for k,v in meta.items():assert expected[k]==v
            sig=fingerprint(b)
            assert sig==expected['g_hash']
            yield 'aligned' if aligned else 'ragged',b,sig
        # A negative control leaves a single common quantizer in the last
        # feed-forward block. No numeric changes to weights or position slices.
        flawed,_=rewrite_window(blob,N,scope=set(range(m['quantizers']-1)))
        b,_=ragged(flawed,N,True,True)
        yield 'one_shared',b,fingerprint(b)


if __name__=='__main__' and '--check-digest' in sys.argv:
    for label,model,digest in gen():print(label,len(model),digest,flush=True)
    raise SystemExit


def static(shape=()):
    return np.broadcast_to(np.uint8(0),shape)


class T:
    __slots__=('a','v')
    def __init__(self,a,v=None):
        self.a=np.asarray(a,dtype='u1')
        self.v=None if v is None else np.asarray(v)
        if self.v is not None:
            assert self.v.shape==self.a.shape and not self.a.any()
    @classmethod
    def c(cls,z):
        z=np.asarray(z)
        return cls(static(z.shape),z)
    def fixed(self):
        if self.v is None:raise ValueError('unknown shape control')
        return self.v
    def axes(self):
        t=self.fixed()
        assert t.ndim==1
        return tuple(map(int,t))
    def independent(self):
        assert not self.a.any()
    def apply(self,op):
        return T(op(self.a),None if self.v is None else op(self.v))


def mask_or(xs):
    a=xs[0]
    for b in xs[1:]:a=np.bitwise_or(a,b)
    return a


def prop(op,X):
    assert not op.domain
    k=op.op_type
    A={f.name:o.helper.get_attribute_value(f) for f in op.attribute}
    u=X[0]
    if k=='Shape':
        assert not A
        return T.c(np.asarray(u.a.shape,dtype='i8'))
    if k=='Gather':
        x,y=X
        assert A.get('axis',0)==0
        if y.v is None:
            x.independent()
            assert x.a.ndim==2 and op.input[1] in ('input_ids','position_ids')
            if op.input[1]=='position_ids':y.independent()
            return T(np.broadcast_to(y.a[...,None],(*y.a.shape,*x.a.shape[1:])))
        return x.apply(lambda a:np.take(a,y.v,axis=0))
    if k=='Unsqueeze':
        axes=X[1].axes()
        return u.apply(lambda a:np.expand_dims(a,axes))
    if k=='Reshape':
        sh=X[1].axes()
        assert not A.get('allowzero',0)
        shape=tuple(i if i else u.a.shape[j] for j,i in enumerate(sh))
        return u.apply(lambda a:a.reshape(shape))
    if k=='Expand':
        sh=np.broadcast_shapes(u.a.shape,X[1].axes())
        return u.apply(lambda a:np.broadcast_to(a,sh))
    if k=='Slice':
        start,end,axes,steps=[x.axes() for x in X[1:]]
        assert len(start)==len(end)==len(axes)==len(steps)
        cuts=[slice(None)]*u.a.ndim
        for a,b,i,s in zip(start,end,axes,steps):cuts[i]=slice(a,b,s)
        return u.apply(lambda x:x[tuple(cuts)])
    if k=='Transpose':
        return u.apply(lambda a:a.transpose(A.get('perm')))
    if k=='Split':
        length=X[1].axes()
        axis=A['axis']
        assert sum(length)==u.a.shape[axis] and len(length)==len(op.output)
        return [T(a) for a in np.split(u.a,np.cumsum(length)[:-1],axis=axis)]
    if k=='Concat':
        axis=A['axis']
        z=np.concatenate([x.a for x in X],axis=axis)
        if all(x.v is not None for x in X):return T(z,np.concatenate([x.v for x in X],axis=axis))
        return T(z)
    if k=='ConstantOfShape':
        sh=u.axes()
        return T(static(sh))
    if k=='Range':
        return T.c(np.arange(*(int(x.fixed().item()) for x in X),dtype='i8'))
    if k in ('ScatterND','Trilu'):
        for x in X:x.independent()
        return T(u.a)
    if k=='Cast':
        assert A['to'] in (TYPE.FLOAT,TYPE.INT32)
        return T(u.a)
    if k=='DequantizeLinear':
        for x in X[1:]:x.independent()
        return T(u.a)
    if k=='DynamicQuantizeLinear':
        assert not A and len(op.output)==3
        t=np.bitwise_or.reduce(u.a,axis=None,initial=np.uint8(0))
        return [T(np.broadcast_to(t,u.a.shape)),T(t),T(t)]
    if k in ('Neg','Cos','Sin','Sigmoid','Sqrt'):
        return T(u.a)
    if k in ('Add','Sub','Mul','Div','Pow','Greater','Equal','Where'):
        res=mask_or([x.a for x in X])
        if all(x.v is not None for x in X):
            args=[x.v for x in X]
            fn={'Add':np.add,'Sub':np.subtract,'Mul':np.multiply,'Greater':np.greater,
                'Equal':np.equal,'Where':np.where}.get(k)
            if fn:return T(res,fn(*args))
        return T(res)
    if k=='ReduceMean':
        assert A['axes']==[-1] and A['keepdims']==1
        return T(np.bitwise_or.reduce(u.a,axis=-1,keepdims=True))
    if k=='Softmax':
        assert A['axis']==-1
        return T(np.broadcast_to(np.bitwise_or.reduce(u.a,axis=-1,keepdims=True),u.a.shape))
    if k in ('MatMul','MatMulInteger'):
        x,y=X[:2]
        assert x.a.ndim>=2 and y.a.ndim>=2 and x.a.shape[-1]==y.a.shape[-2]
        left=np.bitwise_or.reduce(x.a,axis=-1,keepdims=True)
        if all(step==0 for step in y.a.strides) and y.a.size and not y.a.flat[0]:
            right=static((*y.a.shape[:-2],1,y.a.shape[-1]))
        else:
            right=np.bitwise_or.reduce(y.a,axis=-2,keepdims=True)
        z=left|right
        if k=='MatMulInteger':
            assert len(X)==4
            for extra in X[2:]:
                # Zero-point row sharing is conservative when present.
                z|=np.bitwise_or.reduce(extra.a,axis=None)
        return T(z)
    raise NotImplementedError((k,op.name,A))


def audit(label,blob,digest,tag='smol',N=N,H=H):
    assert 1<=N<=8 and H>=1
    m=o.load_model_from_string(blob)
    g=m.graph
    assert len(m.opset_import)==1 and 13<=m.opset_import[0].version<=17
    state={}
    for t in g.initializer:
        if math.prod(t.dims)<=256 and t.data_type in (TYPE.INT32,TYPE.INT64,TYPE.BOOL):
            state[t.name]=T.c(o.numpy_helper.to_array(t))
        else:state[t.name]=T(static(tuple(t.dims)))
    cfgbuf=(CACHE/(tag+'-config.json')).read_bytes()
    assert hashlib.sha256(cfgbuf).hexdigest()==META[tag]['files']['config.json'][2]
    cfg=json.loads(cfgbuf)
    heads=cfg['num_key_value_heads']
    width=cfg['hidden_size']//cfg['num_attention_heads']
    vocab=cfg['vocab_size']
    past=(1,heads,H,width)
    input_shapes={'position_ids':(1,N),'input_ids':(1,N),'attention_mask':(1,H+N)}
    for t in g.input:
        assert t.name not in state
        specs=input_shapes.get(t.name,past)
        ds=t.type.tensor_type.shape.dim
        assert len(ds)==len(specs)
        assert all(not x.HasField('dim_value') or x.dim_value==n for x,n in zip(ds,specs))
        if t.name=='input_ids':
            state[t.name]=T((1<<np.arange(N))[None,:])
        else:
            assert t.name in input_shapes or t.name.startswith('past_key_values.')
            state[t.name]=T(static(input_shapes.get(t.name,past)))
    output_names={z.name for z in g.output}
    count=Counter(v for op in g.node for v in op.input)
    used=Counter()
    for i,op in enumerate(g.node):
        assert all(op.input)
        x=[state[v] for v in op.input]
        # Check that every outgoing cache is constructed by appending new
        # values to its own unmodified old cache. This is a syntactic
        # identity for all input lengths at which this graph is defined.
        if op.output[0].startswith('present.'):
            assert op.op_type=='Concat' and len(x)==2 and len(op.output)==1
            assert op.input[0]==op.output[0].replace('present.','past_key_values.')
            assert {a.name:o.helper.get_attribute_value(a) for a in op.attribute} in ({'axis':2},{'axis':-2})
            assert x[0].a.shape==past and x[1].a.shape==(1,heads,N,width)
            used['prefix_append']+=1
        try:
            if op.op_type=='Slice' and len(x)==4:x.append(T.c(np.ones_like(x[-1].fixed())))
            y=prop(op,x)
        except Exception:
            print(label,i,op.name,op.op_type,[(v.a.shape,None if v.v is None else v.v.tolist()) for v in x],flush=True)
            raise
        used[op.op_type]+=1
        if isinstance(y,T):y=[y]
        assert len(y)==len(op.output)
        for k,r in zip(op.output,y):
            assert k not in state
            state[k]=r
        for v in op.input:
            count[v]-=1
            if count[v]==0 and v not in output_names:state.pop(v)
    assert 'logits' in output_names and len(output_names)==1+2*cfg['num_hidden_layers']
    assert used['prefix_append']==len(output_names)-1
    logits=state['logits'].a
    assert logits.shape==(1,N,vocab)
    masks=np.bitwise_or.reduce(logits,axis=(0,2))
    t=np.asarray([(1<<(i+1))-1 for i in range(N)],dtype='u1')
    bad=np.bitwise_and(masks,np.bitwise_not(t))
    level=[]
    for key in sorted(output_names-{'logits'}):
        assert key.startswith('present.')
        x=state[key].a
        assert x.shape==(1,heads,H+N,width)
        assert not x[:,:,:H,:].any()
        v=np.bitwise_or.reduce(x[:,:,H:,:],axis=(0,1,3))
        level.append(v)
    cache=np.asarray(level)
    invalid_cache=np.bitwise_and(cache,np.bitwise_not(t))
    histogram=Counter(str(list(map(int,v))) for v in cache)
    counts=dict(logit_rows_with_future=int(np.count_nonzero(bad)),
                kv_rows_with_future=int(np.count_nonzero(invalid_cache)),kv_rows=int(cache.size),
                possible_logit_edges=int(np.unpackbits(bad).sum()),possible_kv_edges=int(np.unpackbits(invalid_cache).sum()))
    assert not np.any((masks&t)!=t)
    return dict(graph_hash=digest,onnx_version=o.__version__,nodes=len(g.node),logit_mask=masks.tolist(),
                kv_histogram=dict(histogram),**counts,
                quantizers=used['DynamicQuantizeLinear'],matmuls=used['MatMulInteger'],softmax=used['Softmax'],
                unchanged_old_prefix=used['prefix_append'])


def run():
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    out={}
    for label,model,digest in gen():
        rec=audit(label,model,digest)
        print(label,rec,flush=True)
        if label in ('ragged','aligned'):
            assert rec['possible_logit_edges']==rec['possible_kv_edges']==0
        if label=='one_shared':
            assert rec['possible_logit_edges']==28 and rec['possible_kv_edges']==0
        if label=='base':
            assert rec['possible_logit_edges']==28 and rec['possible_kv_edges']==60*28
        out[label]=rec
    Path('review_dependency.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':run()
