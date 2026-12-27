"""CV. Analyzing the response to a real-zero synthetic vector at the activation zero point."""
from intsafe.mediate import LEAD,CONTROL,mnli
from intsafe.isolate import *
def bias_lut(w):
    # Histograms of adjacent sums. Unsafe mass has to be outside [-128,128].
    k,n=w.shape
    pair=w[0::2].astype(np.int32)+w[1::2]
    node,col=np.nonzero(np.abs(pair)>128)
    h=pair[node,col]
    table=np.empty((256,n),np.int32)
    for z in range(256):
        table[z]=np.bincount(col,weights=clip_difference(z*h),minlength=n).astype(np.int32)
    assert not table[:129].any()
    assert np.array_equal(table[233],clip_difference(pair*233).sum(0))
    return table,(np.abs(pair)>128).sum(0)
def ordering(z,j):
    return dict(lower=int((z>z[j]).sum())+1,upper=int((z>=z[j]).sum()),score=float(z[j]),
               peak=float(z.max()),positive=int((z>0).sum()))
def rank_without_data(w,scale):
    table,risky=bias_lut(w)
    vectors={str(z):np.maximum(0,table[z])*scale for z in (128,160,192,224,255)}
    vectors.update(envelope=table.max(0)*scale,unsafe=risky,amplitude=abs(w.astype('i2')).max(0)*scale)
    return table,{key:ordering(v,LEAD) for key,v in vectors.items()}
def study(folder='data/cvlocal',tiny=False):
    import onnxruntime as rt
    tic=time.monotonic()
    def log(*a):print(*a,round(time.monotonic()-tic,2),flush=True)
    root=Path(folder);root.mkdir(exist_ok=True,parents=True)
    blob=public_file('s8')
    front,tail,k,w,bias=split(blob)
    model=o.load_model_from_string(blob)
    name=model.graph.node[SELECT].input[2]
    key=model.graph.node[SELECT-1].input[1]
    scale=A.to_array(next(v for v in model.graph.initializer if v.name==key)).copy()
    del model
    source=o.load_model_from_string(front)
    source.graph.output.append(H.make_tensor_value_info(name,I.UINT8,[]))
    o.checker.check_model(source)
    f=session(source.SerializeToString());g=session(tail)
    del front,tail,source
    algebra=Algebra(w)
    table,ranks=rank_without_data(w,scale.astype(float))
    log('ranks among',len(scale),[(a,h['lower'],h['upper']) for a,h in ranks.items()])
    for tag in ('rte','mnli'):
        if tag=='rte':
            rows,meta=encode()
            rows=rows[36:]
        else:rows,meta=mnli()
        if tiny:rows=rows[:6]
        result=dict(version=rt.__version__,host=cpu_meta(),sha=sha(blob),tokens=meta,ids=[i['idx'] for i in rows],
                    node=SELECT,lead=LEAD,control=CONTROL,tests=[],ranks=ranks,outputs={},complete=False)
        dest=root/('cv-'+tag+'.json.gz')
        for i in range(0,len(rows),6):
            b=batch(rows[i:i+6])
            data={v.name:a for v,a in zip(f.get_outputs(),f.run(None,b))}
            y=data[k['Y']];x=data[k['X']];zero=int(data[name]);bias=table[zero]
            s=data[k['S']]
            delta,events=algebra.terms(x,y)
            assert not np.any(data[k['signed']]-y) or np.array_equal(y+delta,data[k['signed']])
            assert bias.shape==(y.shape[-1],)
            cut={q:data[q] for q in k['cut'] if q!=k['Y']}
            def run(arm,r):
                out=g.run(None,{**cut,k['Y']:y+r})[0]
                assert np.isfinite(out).all()
                result['outputs'].setdefault(arm,[]).extend(out.tolist())
            run('base',0)
            mean=np.rint(delta.mean(axis=(0,1))).astype('i4')
            # z=128 gives identically zero for every pair. It coincides
            # with 'base' in the bias-only condition and the ordinary mode after subtraction.
            data=dict(n=len(y),z=zero,rows=int(b['attention_mask'].sum()),events=events)
            for which,h in [('lead',LEAD),('random',CONTROL),('layer',None)]:
                if h is None:d=delta;offset=bias;c=mean
                else:
                    d=np.zeros_like(delta);d[...,h]=delta[...,h]
                    offset=np.zeros_like(bias);offset[h]=bias[h]
                    c=np.zeros_like(bias);c[h]=mean[h]
                run(which,d);run(which+'_zero',offset);run(which+'_residual',d-offset)
                run(which+'_mean',d-c)
                true=b['attention_mask'].astype(bool)
                v=d[true]
                data[which]=dict(total=float(np.abs(v.astype('d')*s).sum()),
                    removed=float(np.abs((v-offset).astype('d')*s).sum()),
                    mean=float(np.abs((v-c).astype('d')*s).sum()),
                    zmax=float(abs(offset*s).max()),nrows=int(len(v)))
            result['tests'].append(data)
            if not i%96 or i+6>=len(rows):
                log(tag,'inputs',i+len(y),'zero',zero,'lead ratio',round(data['lead']['removed']/max(.00001,data['lead']['total']),4))
                result['elapsed']=time.monotonic()-tic;persist(dest,result)
        result['complete']=True
        result['hashes']={a:sha(np.asarray(z,'<f4').tobytes()) for a,z in result['outputs'].items()}
        persist(dest,result)
        for key,z in result['outputs'].items():log(tag,key,np.bincount(np.argmax(z,1),minlength=3).tolist())
if __name__=='__main__':study(*sys.argv[1:])
