"""Static count of distinct first-layer value rows over fixed future proposals.

No prompts are read and no ONNX model is executed. All arrays are obtained from
the public SHA-pinned matrix files in decoder_files.json. No token IDs are
written. Run from indexbridge.
"""
from pathlib import Path
from collections import Counter
import os,json,sys,time,math,statistics
os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
from tokenizers import Tokenizer
from review_frontier import META,CACHE,mapped,constants

DE='the of and to a in is it that was for on are as with his they at be this have from or one had by word but not what all were we when your can said there use each which she do how their if will up other about'.split()
DD=['was','could']


def candidates(tag):
    tok=Tokenizer.from_file(str(CACHE/(tag+'-tokenizer.json')))
    cfg=json.loads((CACHE/(tag+'-config.json')).read_text())
    def lone(s):
        ids=tok.encode(' '+s,add_special_tokens=False).ids
        if len(ids)==1:
            assert tok.decode(ids,skip_special_tokens=False)==' '+s
            return ids[0]
    prop=[lone(w) for w in DE if lone(w) is not None][:32]
    pair=[lone(w) for w in DD]
    assert len(set(prop))==32 and None not in pair
    ids=sorted(set(tok.get_vocab().values()))
    ignored=set(tok.get_added_tokens_decoder())
    for k in ('eos','bos','pad'):
        p=cfg.get(k+'_token_id')
        ignored.update(p if isinstance(p,list) else [p])
    ignored.discard(None)
    special=np.asarray([x in ignored for x in ids])
    assert not set(pair+prop)&ignored
    return np.asarray(ids),special,np.asarray(prop+pair)


def normalize(E,gamma,eps,es,ez):
    raw=(E.astype('f4')-ez)*es
    factor=np.float32(1)/np.sqrt((raw*raw).mean(-1,keepdims=True)+eps)
    U=raw*factor*gamma
    assert raw.dtype==U.dtype==np.float32 and np.isfinite(U).all()
    return raw,U


def intervals(x):
    return np.minimum(x.min(-1),np.float32(0)),np.maximum(x.max(-1),np.float32(0))


def parameters(U,extrema=None):
    lo,hi=intervals(U)
    if extrema is not None:
        a,b=extrema
        lo=np.minimum(lo[:,None],a[None,:]);hi=np.maximum(hi[:,None],b[None,:])
    assert (hi>lo).all()
    step=(hi-lo)/np.float32(255)
    offset=np.rint(-lo/step).clip(0,255).astype('i4')
    assert np.isfinite(step).all() and (step>0).all()
    return step,offset


def project(U,step,offset,W,weight_scale,bias):
    z=offset[:,:,None]
    u=U[:,None,:]/step[:,:,None]
    np.rint(u,out=u)
    u+=z
    np.clip(u,0,255,out=u)
    u-=z
    # Products and sums fit int32 here even under the worst-case bound.
    assert U.shape[1]*255*128<2**31
    raw=np.einsum('abc,kc->abk',u.astype('i4'),W,optimize=False)
    assert raw.dtype==np.int32
    out=raw.astype('f4')*(step[:,:,None]*weight_scale)+bias
    assert out.dtype==np.float32 and np.isfinite(out).all()
    return out


def cardinality(arr):
    idx=np.lexsort(np.moveaxis(arr,-1,0),axis=-1)
    ordered=np.take_along_axis(arr,idx[:,:,None],axis=1)
    return 1+(ordered[:,1:]!=ordered[:,:-1]).any(-1).sum(-1)


def labels(s,z):
    return np.stack((s.view('u4'),z.view('u4')),axis=2)


def batch(raw,U,P,base_ext,V,vs,bias):
    s,z=parameters(U,P)
    sf,zf=parameters(raw,base_ext)
    Vout=project(U,s,z,V,vs,bias)
    # Independent-control evaluation on a 2-D subset. Repeating the same
    # parameters for all 34 candidates is an algebraic identity.
    if len(U):
        r,w=parameters(U)
        local_s=np.repeat(r[:,None],2,axis=1)
        local_z=np.repeat(w[:,None],2,axis=1)
        fixed=project(U,local_s,local_z,V,vs,bias)
        assert np.array_equal(fixed[:,0].view('u4'),fixed[:,1].view('u4'))
    rows=[]
    for sl in (slice(0,32),slice(32,None)):
        upper=cardinality(labels(s[:,sl],z[:,sl]))
        lower=cardinality(Vout[:,sl].view('u4'))
        control=cardinality(labels(sf[:,sl],zf[:,sl]))
        assert (lower<=upper).all()
        rows.append(np.column_stack((upper,lower,control)))
    return np.stack(rows,axis=1)


def summarize(rows):
    a,b,c=rows.T
    def describe(q):
        return dict(n=int(len(q)),mean=float(np.mean(q)),median=float(np.median(q)),
                    multi=int((q>1).sum()),at_least_8=int((q>=8).sum()),at_least_16=int((q>=16).sum()),
                    histogram=dict(sorted(Counter(map(int,q)).items())))
    return dict(n=int(len(a)),same_bound=int((a==b).sum()),max_bound_gap=int((a-b).max()),
                exact_scale=describe(a),v_projection_lower=describe(b),raw_scale=describe(c))


def run(tag='smol'):
    ids,special,prop=candidates(tag)
    ref,W,ws,bias=constants(tag,prop)
    assert W.ndim==2 and ws.size==1
    V=np.ascontiguousarray(W[:,:4].T)
    if np.ndim(bias):bias=bias[:4]
    cfg=json.loads((CACHE/(tag+'-config.json')).read_text())
    eps=np.float32(cfg['rms_norm_eps'])
    out=[]
    with mapped(tag) as (nodes,refs,tensor):
        base='model.embed_tokens.weight'
        E=tensor(base+'_quantized')
        gamma=tensor('model.layers.0.input_layernorm.weight').copy()
        es=tensor(base+'_scale').copy()
        ez=tensor(base+'_zero_point').copy()
        assert len(E)==cfg['vocab_size'] and ids.min()>=0 and ids.max()<len(E)
        assert es.size==ez.size==1
        raw,F=normalize(E[prop],gamma,eps,es,ez)
        assert np.array_equal(raw,ref['raw']) and np.array_equal(F,ref['exact'])
        P=intervals(F);D=intervals(raw)
        width=256
        for start in range(0,len(ids),width):
            selected=ids[start:start+width]
            raw,U=normalize(E[selected],gamma,eps,es,ez)
            scores=batch(raw,U,P,D,V,ws,bias)
            out.append(scores)
            if (start//width)%64==0:print(tag,start,len(ids),flush=True)
        del E
    data=np.concatenate(out)
    assert data.shape==(len(ids),2,3)
    result=dict(tag=tag,length=len(ids),excluded=int(special.sum()),projected_columns=4,
                proposals={'DE':32,'DD':2},numpy=np.__version__,hidden=V.shape[1],weights_shape=list(W.shape),
                omitted_vocab_slots=cfg['vocab_size']-len(ids),local_all_rows_equal=True,groups={})
    for j,key in enumerate(('DE','DD')):
        result['groups'][key]=dict(all=summarize(data[:,j]),ordinary=summarize(data[~special,j]))
    return result


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require asserts enabled')
    for key in sys.argv[1:] or ['smol','qwen']:
        now=time.process_time()
        out=run(key)
        Path('review_vocab_'+key+'.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
        print(key,time.process_time()-now,flush=True)
