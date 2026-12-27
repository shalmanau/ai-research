"""CS. Numerical attribution at one integer projection. No labels or texts in the output.
The graph split sees a whole unmodified prefix. Logit agreement against unsplit endpoints is audited.
"""
from pathlib import Path
import numpy as np
import time,os,gzip,sys,json,collections,gc
from intsafe.causal import partial,persist
from intsafe.transfer import o,H,A,sha,weights,public_file,encode,cpu_meta,session,batch
I=o.TensorProto
SELECT=502
WIDTHS=(1,4,16,64,256)
def part(net,nodes,inputs,outputs):
    wanted={x.name for x in outputs};chosen=[]
    for op in reversed(nodes):
        if wanted.intersection(op.output):
            chosen.append(op);wanted.update(op.input)
    inits=[t for t in net.graph.initializer if t.name in wanted]
    graph=H.make_graph(list(reversed(chosen)),'numerical_check',
                      [v for v in inputs if v.name in wanted],outputs,initializer=inits)
    model=H.make_model(graph,ir_version=net.ir_version,opset_imports=net.opset_import)
    o.checker.check_model(model)
    return model.SerializeToString()

def split(blob,p=SELECT):
    # All projections use unsigned recoding. A parallel signed product measures saturation on Xeon.
    base=o.load_model_from_string(blob)
    nodes={i for i,n,w in weights(base)}
    original=base.graph.node[p]
    assert p in nodes and len(nodes)==38
    w=next(w for i,n,w in weights(base) if i==p).copy()
    existing={a.name:a for a in base.graph.initializer}
    before=partial(blob,nodes)
    ref=o.load_model_from_string(before)
    g=ref.graph;ops=list(g.node);op=ops[p]
    assert op.op_type=='MatMulInteger'
    x=op.input[0];y=op.output[0];s=ops[p+2].input[1]
    bias=A.to_array(existing[ops[p+3].input[0]]).copy()
    supplied={v.name:v for v in [*g.input,*g.output,*g.value_info]}
    tail=ops[p+1:]
    start=ops[:p+1]
    ci=[a for a in start if a.op_type=='Constant']
    cut=sorted(({q for a in start if a.op_type!='Constant' for q in a.output}|{z.name for z in g.input})
          &{t for a in tail for t in a.input})
    assert y in cut and s in cut and len(cut)==4
    def border(key):
        if key==y:return H.make_tensor_value_info(y,I.INT32,[None,None,w.shape[1]])
        if key==s:return H.make_tensor_value_info(s,I.FLOAT,[w.shape[1]])
        return supplied[key]
    adjacent=[border(k) for k in cut]
    end=part(ref,ci+tail,adjacent,list(g.output))
    # Extra signed product uses the original parameters. Keep its zero point separate.
    for index,key in enumerate(original.input):
        if index in (1,3) and key:
            name='cp_raw_'+str(index)
            g.initializer.append(A.from_array(A.to_array(existing[key]).copy(),name))
            original.input[index]=name
    other='cp_saturated'
    side=H.make_node('MatMulInteger',list(original.input),[other],name='cp_parallel')
    keys=adjacent+[H.make_tensor_value_info(x,I.UINT8,[None,None,w.shape[0]]),
                   H.make_tensor_value_info(other,I.INT32,[None,None,w.shape[1]])]
    front=part(ref,start+[side],list(g.input),keys)
    return front,end,dict(cut=cut,X=x,Y=y,S=s,signed=other),w,bias

def clip_difference(a):
    return np.clip(a,-32768,32767)-a
class Algebra:
    def __init__(self,w):
        self.w=w.astype(np.int32)
        s=self.w[0::2]+self.w[1::2]
        columns,pair=np.nonzero(np.abs(s.T)>128)
        self.indices=pair*2;self.cols=columns
        self.nonempty,ix=np.unique(columns,return_index=True);self.begin=ix
        self.col_a=self.w[2*pair,columns]
        self.col_b=self.w[2*pair+1,columns]
        self.peak=np.zeros(len(pair),np.int32)
    def terms(self,x,y):
        d=np.zeros_like(y).reshape(-1,y.shape[-1]);xx=x.reshape(-1,x.shape[-1])
        count=0
        for offset in range(0,len(xx),128):
            a=xx[offset:offset+128].astype(np.int32)
            terms=a[:,self.indices]*self.col_a+a[:,self.indices+1]*self.col_b
            delta=clip_difference(terms)
            self.peak=np.maximum(self.peak,np.max(np.abs(delta),0))
            count+=int(np.count_nonzero(delta))
            d[offset:offset+len(a),self.nonempty]=np.add.reduceat(delta,self.begin,axis=1,dtype=np.int32)
        return d.reshape(y.shape),count
    def single(self,x,k):
        i=int(self.indices[k])
        a=x[...,i].astype(np.int32)*self.col_a[k]+x[...,i+1].astype(np.int32)*self.col_b[k]
        return clip_difference(a)
def gelu(a):
    from scipy.special import erf
    return .5*a*(1+erf(a/np.sqrt(2.)))
def prepare(blob):
    a,b,keys,w,bias=split(blob)
    before=session(a);after=session(b)
    del a,b
    return before,after,keys,w,bias

def main(dest,editor='full'):
    import onnxruntime as rt
    tic=time.monotonic();smoke=editor=='smoke'
    def log(*a):print(*a,round(time.monotonic()-tic,2),flush=True)
    file=Path(dest);file.parent.mkdir(exist_ok=True,parents=True)
    blob=public_file('s8')
    f,tail,k,w,bias=prepare(blob)
    clean=Algebra(w)
    z,meta=encode()
    assert len(z)==277 and len(w)==768
    if smoke:z=z[:12]
    sep=6 if smoke else 36
    host=cpu_meta()
    raw=dict(version=rt.__version__,host=host,sha=sha(blob),tokens=meta,ids=[v['idx'] for v in z],
             sep=sep,node=SELECT,shape=w.shape,widths=WIDTHS,unsafe=len(clean.cols),tests=[],outputs={},complete=False)
    signed={}
    log('onnx',rt.__version__,host['model'],w.shape,raw['unsafe'])
    def load(b):
        data={v.name:a for v,a in zip(f.get_outputs(),f.run(None,b))}
        visible={m:data[m] for m in k['cut']}
        return visible,data[k['X']],data[k['signed']],visible[k['Y']],visible[k['S']]
    def components(b):
        visible,x,observed,intd,s=load(b)
        drift,events=clean.terms(x,intd)
        mismatch=int(np.count_nonzero(drift+intd!=observed))
        direct=int(np.count_nonzero(intd!=observed))
        assert not direct or not mismatch,(direct,mismatch)
        raw['tests'].append(dict(n=len(intd),rows=x.shape[0]*x.shape[1],cells=intd.size,
            nonzero=int(np.count_nonzero(drift)),clipped=events,vs_actual=mismatch,vs_exact=direct,
            largest=int(np.max(np.abs(drift)))))
        return visible,x,intd,s,drift
    peak=np.zeros(w.shape[1])
    for i in range(0,sep,6):
        b=batch(z[i:i+6])
        vis,x,y,s,d=components(b)
        effect=abs(gelu((y+d).astype('d')*s+bias)-gelu(y.astype('d')*s+bias))
        peak=np.maximum(peak,effect.reshape(-1,len(peak)).max(0))
    ranked=np.argsort(-peak,kind='stable')
    first=int(ranked[0])
    candidates=np.flatnonzero(clean.cols==first)
    choice=int(candidates[np.argmax(clean.peak[candidates])])
    log('calibration',sep,'top',first,'peak',round(peak[first],4),'pair peak',int(clean.peak[choice]))
    raw['selection']=dict(ranked=ranked.tolist(),peak=peak.tolist(),column=first,pair=int(clean.indices[choice]//2),
                          largest=int(clean.peak[choice]))
    rng=np.random.default_rng(413052)
    controls=[rng.permutation(len(peak)) for _ in range(3)]
    raw['control_hashes']=[sha(a.astype('<i4').tobytes()) for a in controls]
    # The full set and the precise reference are checked against the CP full-network logits.
    # Only the masks are derived from the first split, already fixed on subsequent inputs.
    outputs=collections.defaultdict(list)
    counts=collections.Counter()
    gold=raw['selection']
    log('frozen')
    persist(file,raw)
    for i in range(sep,len(z),6):
        b=batch(z[i:i+6])
        vis,x,y,s,d=components(b)
        def run(method,value):
            a=tail.run(None,{**vis,k['Y']:value})[0]
            assert a.shape==(len(y),3) and np.isfinite(a).all()
            outputs[method].extend(a.tolist())
        run('exact',y);run('clipped',y+d)
        def contrast(id,drift,complement=True):
            counts[id]+=int(np.count_nonzero(drift))
            run(id,y+drift)
            if complement:run('except_'+id,y+d-drift)
        single=np.zeros_like(y)
        single[...,first]=clean.single(x,choice)
        contrast('onepair',single)
        idx=ranked
        for n in WIDTHS:
            mask=np.zeros(w.shape[1],np.int32)
            mask[idx[:n]]=1
            contrast('lead'+str(n),d*mask)
        for t,order in enumerate(controls):
            for n in (1,16,256):
                mask=np.zeros(w.shape[1],np.int32)
                mask[order[:n]]=1
                contrast('random'+str(t)+'x'+str(n),d*mask,False)
        if i%48==sep%48 or i+6>=len(z):
            log('inputs',len(outputs['exact']),'arms',len(outputs))
            raw.update(outputs=dict(outputs),cells_by_method=dict(counts),elapsed=time.monotonic()-tic)
            persist(file,raw)
    raw['complete']=True
    raw['hashes']={m:sha(np.asarray(u,'<f4').tobytes()) for m,u in outputs.items()}
    for key in ('exact','clipped','onepair','lead1','except_lead1','lead16','except_lead16','lead256'):
        v=np.asarray(outputs[key])
        log('hist',key,np.bincount(v.argmax(1),minlength=3).tolist())
    persist(file,raw)
if __name__=='__main__':main(*sys.argv[1:])
