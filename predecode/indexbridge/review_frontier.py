"""Static check of the first decoder value projection, no model execution.

Only the public SHA-pinned ONNX files in decoder_files.json are read. Only
needed constants are mapped. We skip the remaining initializer payloads to
reduce memory on the small CPU machine.
"""
from pathlib import Path
from collections import Counter
import sys
if Path('../cache/cflib').is_dir():
    sys.path.insert(0,str(Path('../cache/cflib').resolve()))
import json,mmap,gzip,hashlib,struct,statistics,math
from contextlib import contextmanager
import numpy as np
from onnx import NodeProto,TensorProto,numpy_helper


META=json.loads(Path('../intsafe/decoder_files.json').read_text())
CACHE=Path('../cache/cq')
DATA=Path('../data/dblocal')


def varint(raw,i):
    v=0
    for j in range(10):
        c=raw[i];i+=1
        v|=(c&127)<<(7*j)
        if c<128:return v,i
    raise ValueError('bad varint')


def fields(raw,i,end):
    while i<end:
        tag,i=varint(raw,i)
        kind=tag&7
        if kind==0:
            _,i=varint(raw,i)
        elif kind==1:i+=8
        elif kind==5:i+=4
        elif kind==2:
            n,i=varint(raw,i)
            assert i+n<=end
            yield tag>>3,i,i+n
            i+=n
        else:raise ValueError('unsupported protobuf wire type')
    assert i==end


@contextmanager
def mapped(tag):
    model=CACHE/(tag+'-model_int8.onnx')
    _,size,digest=META[tag]['files']['onnx/model_int8.onnx']
    with model.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        assert len(data)==size and hashlib.sha256(data).hexdigest()==digest
        graph=next((i,end) for k,i,end in fields(data,0,len(data)) if k==7)
        nodes=[];refs={}
        for k,i,end in fields(data,*graph):
            if k==1:
                op=NodeProto()
                op.ParseFromString(data[i:end])
                nodes.append(op)
            if k==5:
                sub=list(fields(data,i,end))
                name=next(data[a:b].decode() for f,a,b in sub if f==8)
                body=next(((a,b) for f,a,b in sub if f==9),None)
                assert name not in refs
                refs[name]=(i,end,body)
        def tensor(name):
            i,end,body=refs[name]
            if body is None or end-i<65536:
                v=TensorProto();v.ParseFromString(data[i:end]);return numpy_helper.to_array(v)
            a,b=body
            # Array is mapped only for selected int8/float32 static weights.
            kind=dims=None;where=i;shape=[]
            while where<end:
                stamp,where=varint(data,where)
                if stamp&7==0:
                    val,where=varint(data,where)
                    if stamp>>3==1:shape.append(val)
                    if stamp>>3==2:kind=val
                elif stamp&7==2:
                    n,where=varint(data,where)
                    if stamp>>3==1:
                        last=where+n
                        while where<last:
                            dim,where=varint(data,where)
                            shape.append(dim)
                    else:where+=n
                else:raise ValueError(name)
            dtype={TensorProto.FLOAT:'<f4',TensorProto.INT8:'i1',TensorProto.UINT8:'u1'}[kind]
            assert math.prod(shape)*np.dtype(dtype).itemsize==b-a
            return np.ndarray(shape=shape,dtype=dtype,buffer=data,offset=a)
        yield nodes,refs,tensor


def show(tag):
    with mapped(tag) as (nodes,refs,tensor):
        print(tag,'nodes',len(nodes),'initializers',len(refs))
        for op in nodes:
            if 'embed_tokens' in op.name or 'layers.0/input_layernorm' in op.name or 'layers.0/self_attn/v_proj' in op.name:
                print(op.op_type,op.name,'|',','.join(x[:100] for x in op.input))
        for k in refs:
            if ('embed_tokens' in k or 'layers.0.input_layernorm' in k or 'layers.0.self_attn.v_proj' in k):
                print(k,tensor(k).shape)


def constants(tag,ids):
    with mapped(tag) as (nodes,refs,tensor):
        def read(name):
            return tensor(name).copy()
        def find(s):
            m=[op for op in nodes if op.name==s]
            assert len(m)==1
            return m[0]
        emb='model.embed_tokens.weight'
        E=tensor(emb+'_quantized')[ids].astype(np.float32)
        es=read(emb+'_scale')
        ez=read(emb+'_zero_point')
        W=read('model.layers.0.input_layernorm.weight')
        name='/model/layers.0/self_attn/v_proj/MatMul_quant'
        mat=find(name)
        dql=find('/model/layers.0/input_layernorm/Mul_1_output_0_QuantizeLinear')
        assert dql.op_type=='DynamicQuantizeLinear' and mat.op_type=='MatMulInteger'
        assert dql.output[0]==mat.input[0] and dql.output[2]==mat.input[2]
        ws=find(name+'_scales_mul')
        assert ws.op_type=='Mul' and ws.input[0]==dql.output[1]
        V=read(mat.input[1])
        vs=read(ws.input[1])
        vz=read(mat.input[3])
        assert not np.any(vz) and V.dtype==np.int8
        bias_name='model.layers.0.self_attn.v_proj.bias'
        bias=read(bias_name) if bias_name in refs else np.float32(0)
        cfg=json.loads((CACHE/(tag+'-config.json')).read_text())
        delta=np.float32(cfg['rms_norm_eps'])
        X=(E-ez)*es
        factor=np.float32(1)/np.sqrt((X*X).mean(-1,keepdims=True)+delta)
        Z=X*factor
        U=Z*W
        assert U.dtype==np.float32 and U.shape[-1]==V.shape[0]
        variables=dict(raw=X,no_gamma=Z,no_rms=X*W,exact=U)
        return variables,V.astype(np.int32),vs,bias


def cal(x):
    low=np.minimum(x.min(-1),0)
    high=np.maximum(x.max(-1),0)
    return low,high


def shared(low,high,shift=0):
    lo=np.minimum(low[:,0:1],np.roll(low[:,1:],shift,axis=0))
    hi=np.maximum(high[:,0:1],np.roll(high[:,1:],shift,axis=0))
    assert np.all(hi>lo)
    return lo,hi


def compare_ranges(vals,shift=0):
    low,high=cal(vals)
    lo,hi=shared(low,high,shift)
    return (lo[:,0]!=lo[:,1])|(hi[:,0]!=hi[:,1])


def values(X,W,scale,bias,dynamic=True):
    low,high=cal(X)
    lo,hi=shared(low,high)
    if not dynamic:
        lo,hi=(np.repeat(x[:,0:1],2,axis=1) for x in (low,high))
    step=(hi-lo)/np.float32(255)
    offset=np.rint(-lo/step).clip(0,255).astype(np.int32)
    q=np.rint(X[:,0:1,:]/step[:,:,None]).astype(np.int32)
    quantized=(q+offset[:,:,None]).clip(0,255)-offset[:,:,None]
    raw=quantized@W
    out=raw.astype(np.float32)*(step[:,:,None]*scale)+bias
    assert out.dtype==np.float32 and np.isfinite(out).all()
    counts=(out[:,0].view('u4')!=out[:,1].view('u4')).sum(1)
    factor=np.maximum(step[:,0],step[:,1])/np.minimum(step[:,0],step[:,1])
    return counts,factor,((offset[:,0]!=offset[:,1])|(step[:,0]!=step[:,1]))


def confusion(guess,truth):
    t,p=np.asarray(truth,dtype=bool),np.asarray(guess,dtype=bool)
    assert p.shape==t.shape
    return dict(n=len(t),equal=int((t==p).sum()),tp=int((p&t).sum()),tn=int((~p&~t).sum()),
            fp=int((p&~t).sum()),fn=int((~p&t).sum()))


def summary(X,V,vs,bias,rows,mask):
    arms=[r['arms']['base'] for r in rows]
    local=[r['arms'].get('local') for r in rows]
    view=X['exact']
    a=np.flatnonzero(mask)
    baseline=np.array([r['retained']['layers'][1] for r in arms])[a]
    layer=np.array([sum(r['retained']['layers'][:2])>0 for r in arms])[a]
    full=np.array([bool(r['retained']['changed']) for r in arms])[a]
    U=view[a]
    predicted=compare_ranges(U)
    v,factor,newcal=values(U,V,vs,bias)
    alt=values(U,V,vs,bias,False)[0]
    assert not alt.any()
    diffs=[]
    for j in range(1,len(a)):
        z=compare_ranges(U,j)
        diffs.append(int((z==layer).sum()))
    med=lambda z:float(np.median(z)) if len(z) else None
    d=dict(n=len(a),observed_layer0=int(layer.sum()),actual_v_changes=dict(sorted(Counter(map(int,baseline)).items())),
           predicted_v_changes=dict(sorted(Counter(map(int,v)).items())),
           count_match=int((v==baseline).sum()),max_absolute_count_error=int(abs(v-baseline).max()),
           range_control={k:confusion(compare_ranges(z[a]),layer) for k,z in X.items()},
           step_and_zero=confusion(newcal,layer),value_changed=confusion(v>0,baseline>0),
           any_layer=confusion(predicted,full),
           negative_shift_match=[min(diffs),med(diffs),max(diffs)],
           shifts_at_least_actual=sum(val>=int((predicted==layer).sum()) for val in diffs))
    if all(local[i] for i in a):
        ref=np.array([local[i]['retained']['layers'][1] for i in a])
        d['local_count_match']=int((alt==ref).sum())
    if all(arms[i]['eligible'] for i in a):
        shifted=np.array([bool(arms[i]['changed']) for i in a])
        d['output_change']=confusion(predicted,shifted)
        d['scale_ratio_when_changed']=med(factor[shifted])
        d['scale_ratio_unchanged']=med(factor[~shifted])
    return d


def run(tag='smol'):
    log=json.loads(gzip.decompress((DATA/('db-'+tag+'.json.gz')).read_bytes()))
    assert log['model']==META[tag] and log['start']==32 and log['flag']
    seq=log['runs']
    ids=np.asarray([[r[k] for k in ('a','b','c')] for r in seq])
    vars,V,vs,bias=constants(tag,ids)
    sample=np.array([r['arms']['base']['eligible'] for r in seq])
    return dict(tag=tag,complete=log['complete'],projection=list(V.shape),
                all=summary(vars,V,vs,bias,seq,np.ones(len(seq),dtype=bool)),
                eligible=summary(vars,V,vs,bias,seq,sample))


if __name__=='__main__':
    if not __debug__: raise RuntimeError('checks require asserts enabled')
    out=run(*sys.argv[1:])
    print(out)
    Path('review_frontier_'+out['tag']+'.json').write_text(json.dumps(out,indent=2)+'\n')
