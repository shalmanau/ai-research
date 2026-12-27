"""CU. Independent cross-corpus test and decomposition into one contribution and all other coordinates.
All texts are input only, labels are read exclusively by mediate_eval.py.
"""
from intsafe.isolate import *
from intsafe.transfer import cpu_meta
from factcheck.cpu_probe import checksum
from urllib.request import urlopen
import hashlib
URL='https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/validation_matched-00000-of-00001.parquet'
DATA_SHA='7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421'
LEAD=684
CONTROL=2339
def mnli_file():
    path=Path('cache/cq/mnli.pq')
    if path.exists():b=path.read_bytes()
    else:
        for i in range(3):
            try:
                with urlopen(URL,timeout=75) as f:b=f.read()
                break
            except Exception:
                if i==2:raise
                time.sleep(2**i)
    assert sha(b)==DATA_SHA
    return b
def mnli():
    import pyarrow as pa,pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tab=pq.ParquetFile(pa.BufferReader(mnli_file())).read(columns=['idx','premise','hypothesis'],use_threads=False)
    assert len(tab)==len(set(tab['idx'].to_pylist()))==9815
    rows=sorted(tab.to_pylist(),key=lambda z:sha(('CU-mnli/'+str(z['idx'])).encode()))[:1024]
    t=Tokenizer.from_str(public_file('tokenizer').decode())
    t.no_padding();t.enable_truncation(max_length=256)
    pairs=[(r['premise'],r['hypothesis']) for r in rows]
    enc=t.encode_batch(pairs)
    for i,e in enumerate(enc):
        assert all(e.attention_mask) and e.ids==t.encode(*pairs[i]).ids
    ordered=sorted(range(len(rows)),key=lambda i:len(enc[i].ids))
    clean=[dict(idx=int(rows[i]['idx']),ids=enc[i].ids) for i in ordered]
    return clean,dict(n=len(clean),data_sha=DATA_SHA,ordered_input_sha256=checksum(rows),token_ids_sha256=checksum(clean),
                      n_truncated=sum(bool(t.overflowing) for t in enc),minlen=len(clean[0]['ids']),maxlen=len(clean[-1]['ids']))
def parts(blob):
    # The first subnetwork is the archived CS split, unchanged. The additional split
    # follows the second linear map immediately before bias and residual addition.
    front,_,key,w,_=split(blob)
    raw=o.load_model_from_string(blob)
    pos=set(i for i,_,_ in weights(raw))
    v=next(a for i,_,a in weights(raw) if i==513).copy()
    assert v.shape==(3072,768)
    code=partial(blob,pos)
    ref=o.load_model_from_string(code);g=ref.graph;ops=list(g.node)
    top={v.name:v for v in [*g.input,*g.output,*g.value_info]}
    hidden=ops[515].output[0];conf=ops[512].output[0]
    q,step,zp=ops[511].output
    assert ops[511].op_type=='DynamicQuantizeLinear'
    assert ops[515].op_type=='Mul'
    side=[top[k] for k in key['cut'] if k not in (key['Y'],key['S'])]
    assert len(side)==2
    arg=[H.make_tensor_value_info(key['Y'],I.INT32,[None,None,3072]),H.make_tensor_value_info(key['S'],I.FLOAT,[3072])]
    ret=[H.make_tensor_value_info(hidden,I.FLOAT,[None,None,768]),
         H.make_tensor_value_info(q,I.UINT8,[None,None,3072]),
         H.make_tensor_value_info(zp,I.UINT8,[]),H.make_tensor_value_info(conf,I.FLOAT,[768]),
         H.make_tensor_value_info(step,I.FLOAT,[])]
    const=[op for op in ops[:503] if op.op_type=='Constant']
    middle=part(ref,const+ops[503:516],arg,ret)
    end=part(ref,const+ops[516:],side+[ret[0]],list(g.output))
    return front,middle,end,code,key,w,v,hidden

class Parts:
    def __init__(self,blob):
        front,middle,end,code,k,w,v,hidden=parts(blob)
        self.a=session(front);self.b=session(middle);self.c=session(end)
        self.std=session(blob);self.exact=session(code)
        self.k=k;self.w=w.astype(np.int32);self.v=v.astype('d');self.hidden=hidden
        self.tensor=[a.name for a in self.a.get_outputs()]
        self.suffix=[a.name for a in self.c.get_inputs() if a.name!=hidden]
    def integer(self,x,h):
        w=self.w[:,h]
        ix=np.flatnonzero(abs(w[::2]+w[1::2])>128)*2
        a=x[...,ix].astype(np.int32)*w[ix]+x[...,ix+1].astype(np.int32)*w[ix+1]
        return clip_difference(a).sum(-1,dtype=np.int32)
    def trial(self,b):
        gross=self.a.run(None,b)
        m=dict(zip(self.tensor,gross))
        feed={a:m[a] for a in self.suffix}
        key=self.k;y=m[key['Y']];x=m[key['X']];s=m[key['S']]
        d=m[key['signed']]-y
        def observed(h):
            v=self.integer(x,h)
            if np.any(d):assert np.array_equal(v,d[...,h])
            return v
        v=observed(LEAD);control=observed(CONTROL)
        if not np.any(d):
            d,n=Algebra(self.w).terms(x,y)
        standard=self.std.run(None,b)[0]
        truth=self.exact.run(None,b)[0]
        decisions={'stock':standard,'whole':truth}
        def suffix(label,visible):
            row=self.c.run(None,{**feed,self.hidden:np.ascontiguousarray(visible,dtype='f')})[0]
            assert np.isfinite(row).all()
            decisions[label]=row
        def prepare(z):
            out,q,zp,combined,step=self.b.run(None,{key['Y']:z,key['S']:s})
            assert q.shape==y.shape
            # Integer contribution scaled in each world separately. Quantized
            # weights were shifted by 128 with a matching zero point, so v is centered.
            single=(q[...,LEAD].astype('d')-float(zp))[...,None]*self.v[LEAD]*combined.astype('d')
            return out,single,q,float(step),int(zp)
        base,a,q0,step0,zp0=prepare(y)
        y1=y.copy();y1[...,LEAD]+=v
        new,c,q1,step1,zp1=prepare(y1)
        direct=c-a
        nuisance=(new.astype('d')-base)-direct
        suffix('base',base);suffix('channel',new)
        suffix('direct',base+direct);suffix('scale',base+nuisance)
        for frac in (16,8,4,2):
            suffix('dose1of'+str(frac),base+direct/frac)
        suffix('dose3of4',base+direct*.75)
        delta=direct.copy();delta[:,1:]=0
        suffix('start',base+delta);suffix('others',base+(direct-delta))
        y2=y.copy();y2[...,CONTROL]+=control
        suffix('random',prepare(y2)[0])
        suffix('layer',prepare(y+d)[0])
        mask=b['attention_mask'].astype(bool)
        def ss(z):return float((z[mask].astype('d')**2).sum())
        def norm(z):
            return float(np.max(np.linalg.norm(z[mask],axis=-1)))
        stats=dict(rows=len(y),width=y.shape[1],valid=int(mask.sum()),step0=step0,step1=step1,zp0=zp0,zp1=zp1,
                   nnz_other=int(np.count_nonzero((q0!=q1)[mask])-np.count_nonzero((q0[...,LEAD]!=q1[...,LEAD])[mask])),
                   direct_sq=ss(direct),scale_sq=ss(nuisance),base_sq=ss(base),total_sq=ss(new.astype('d')-base),
                   dmax=norm(direct),rmax=norm(nuisance),shifted=int(np.count_nonzero(v[mask])),
                   standard_avx2=int(np.count_nonzero(m[key['signed']]-y)),saturation=int(np.count_nonzero(d)))
        return decisions,stats

def main(folder='.',smoke=False):
    import onnxruntime as rt
    tic=time.monotonic()
    def log(*a):print(*a,round(time.monotonic()-tic,2),flush=True)
    root=Path(folder);root.mkdir(exist_ok=True,parents=True)
    blob=public_file('s8')
    parts_=Parts(blob)
    log('model ready',rt.__version__)
    for name in ('rte','mnli'):
        if name=='rte':
            items,meta=encode()
            items=items[36:]
        else:items,meta=mnli()
        if smoke:items=items[:6]
        result=dict(version=rt.__version__,host=cpu_meta(),sha=sha(blob),tokens=meta,ids=[i['idx'] for i in items],
                    node=SELECT,lead=LEAD,control=CONTROL,tests=[],outputs={},complete=False)
        dest=root/('cu-'+name+'.json.gz')
        log(name,len(items))
        for i in range(0,len(items),6):
            row,stat=parts_.trial(batch(items[i:i+6]))
            for k,v in row.items():result['outputs'].setdefault(k,[]).extend(v.tolist())
            result['tests'].append(stat)
            if i%96==0 or i+6>=len(items):
                log(name,'processed',i+stat['rows'],'ratio',round(stat['step1']/stat['step0'],3))
                result['elapsed']=time.monotonic()-tic
                persist(dest,result)
        result['hashes']={m:sha(np.asarray(x,'<f4').tobytes()) for m,x in result['outputs'].items()}
        result['complete']=True;persist(dest,result)
        for k,v in result['outputs'].items():
            log(name,k,np.bincount(np.argmax(v,1),minlength=3).tolist())
if __name__=='__main__':main(*sys.argv[1:])
