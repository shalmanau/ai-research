"""CP. Paired channel reordering without padding, plus one-at-a-time causal tests for signed U8×S8.
Only uses the pinned small NLI model for a numerical audit. No labels are requested.
"""
from pathlib import Path
import os,json,gzip,sys,time,gc,hashlib
import numpy as np
from intsafe.transfer import public_file,cpu_meta,encode,session,batch,o,H,A,sha,weights,violations
def permutations(blob,seed=None):
    """Fixed order preparation per projection, identical order for all output columns."""
    net=o.load_model_from_string(blob)
    g=net.graph
    pos={i:w for i,op,w in weights(net)}
    init={p.name:p for p in g.initializer}
    used=[t for n in g.node for t in n.input]
    nodes=[];summary=[]
    for i,op in enumerate(g.node):
        if i not in pos:nodes.append(op);continue
        w=pos[i];k,n=w.shape
        good,bad=violations(w)
        ix=(np.arange(k) if seed is None else np.random.default_rng(seed+19321*i).permutation(k))
        assert np.array_equal(np.sort(ix),np.arange(k))
        ix=ix.astype('<i8')
        z=np.ascontiguousarray(w[ix])
        assert np.array_equal(z[np.argsort(ix)],w)
        start=op.input[0];name=op.input[1]
        assert used.count(name)==1
        prefix='__cp_'+str(i)
        init[name].CopyFrom(A.from_array(z,name))
        idx=prefix+'_idx';d=prefix+'_x'
        g.initializer.append(A.from_array(ix,idx))
        nodes.append(H.make_node('Gather',[start,idx],[d],axis=-1,name=prefix+'_gather'))
        op.input[0]=d;nodes.append(op)
        summary.append(dict(node=i,initial=[good,bad],changed=violations(z),permutation=sha(ix.tobytes())))
    del g.node[:];g.node.extend(nodes)
    o.checker.check_model(net)
    return net.SerializeToString(),summary

def partial(blob,repair):
    """Activate the exact unsigned encoding only at the selected original operation IDs."""
    net=o.load_model_from_string(blob)
    kept=set(repair);seen=set()
    g=net.graph
    init={p.name:p for p in g.initializer}
    used=[t for n in g.node for t in n.input]
    projs=list(weights(net))
    for i,op,w in projs:
        if i not in kept:continue
        k,n=w.shape
        name=op.input[1];assert used.count(name)==1
        b=np.ascontiguousarray((w.astype(np.int16)+128).astype('u1'))
        assert np.array_equal(b.astype(np.int16)-128,w)
        init[name].CopyFrom(A.from_array(b,name))
        if len(op.input)==3:op.input.append('')
        offset='__cp_zp_'+str(i)
        g.initializer.append(A.from_array(np.full(n,128,dtype='u1'),offset))
        op.input[3]=offset
        seen.add(i)
    assert seen==kept
    # Retain all other graph parameters, including those used through other outputs.
    consumed={a for q in g.node for a in q.input}|{x.name for x in g.output}|{x.name for x in g.input}
    remain=[x for x in g.initializer if x.name in consumed]
    del g.initializer[:];g.initializer.extend(remain)
    o.checker.check_model(net)
    return net.SerializeToString()

def summary(x,y):
    pred=x.argmax(-1);ref=y.argmax(-1)
    return dict(n=len(x),different=int(np.count_nonzero(pred!=ref)),binary=int(np.count_nonzero((pred==1)!=(ref==1))),
        hist=np.bincount(pred,minlength=3).tolist(),mse=float(np.mean((x.astype('d')-y)**2)),
        diff_logits=int(np.count_nonzero(x!=y)))
def selected(table):
    def order(row):
        return (-row['different'],-row['mse'],row['node'])
    return min(table,key=order)['node']
def persist(file,data):
    temp=file.with_suffix('.partial')
    raw=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    temp.write_bytes(gzip.compress(raw,mtime=0));temp.replace(file)

def main(path,kind='all'):
    import onnxruntime as rt
    st=time.monotonic()
    def elapsed():return round(time.monotonic()-st,3)
    print('versions',rt.__version__,o.__version__,np.__version__,flush=True)
    file=Path(path);file.parent.mkdir(exist_ok=True,parents=True)
    tiny=kind=='smoke'
    blob=public_file('s8')
    items,info=encode()
    ops={i:op.name for i,op,w in weights(o.load_model_from_string(blob))}
    assert len(ops)==38
    if tiny:items=items[:12]
    groups=[batch(items[j:j+6]) for j in range(0,len(items),6)]
    ndev=1 if tiny else 6
    m=ndev*6
    meta=dict(host=cpu_meta(),version=rt.__version__,onnx=o.__version__,numpy=np.__version__,input_sha=sha(blob),
              tokens=info,n=len(items),ids=[v['idx'] for v in items],calibration=m,layers=ops)
    data=dict(metadata=meta,runs={},complete=False,calibration={})
    print('inputs',len(items),'s',elapsed(),flush=True)
    def run(code,flag=False,save=None,portion='full'):
        start=time.monotonic()
        model=session(code,flag)
        sample=groups if portion=='full' else (groups[:ndev] if portion=='dev' else groups[ndev:])
        outputs=[model.run(None,b)[0] for b in sample]
        z=np.concatenate(outputs)
        assert np.isfinite(z).all() and z.shape[1]==3
        if save is not None:
            data['runs'][save]=dict(input_model=sha(code),flag=flag,logits=z.tolist(),portion=portion,
                    output_sha=sha(z.astype('<f4').tobytes()),seconds=time.monotonic()-start)
            print('result',save,len(z),np.bincount(z.argmax(-1),minlength=3).tolist(),elapsed(),flush=True)
            persist(file,data)
        del model
        return z
    allnodes=set(ops)
    stock=run(blob,save='ordinary')
    flag=run(blob,True,'flag')
    correct=run(partial(blob,allnodes),save='widen')
    data['correct_vs_flag']=summary(correct,flag)
    if kind=='all' or tiny:
        for i in range(-1,2 if tiny else 16):
            seed=None if i==-1 else 5847032+i
            key='identity' if i==-1 else 'perm%02d'%i
            code,trace=permutations(blob,seed)
            z=run(code,save=key)
            item=data['runs'][key]
            item.update(permutations=trace,seed=seed,vs_stock=summary(z,stock),vs_correct=summary(z,correct))
            if i<2:
                accurate=run(code,True,key+'flag')
                data['runs'][key+'flag']['vs_correct']=summary(accurate,correct)
            del code
            if i%4==0:gc.collect()

        for label,base in [('expose_one',correct),('protect_one',stock)]:
            measures=[]
            for j,i in enumerate(sorted(ops)[:2] if tiny else sorted(ops)):
                repair=(allnodes-{i}) if label=='expose_one' else {i}
                dev=run(partial(blob,repair),portion='dev')
                measures.append(dict(node=i,**summary(dev,base[:m]),logits=dev.tolist()))
                if j%6==0:
                    gc.collect()
                    print(label,j+1,i,'different',measures[-1]['different'],elapsed(),flush=True)
            data['calibration'][label]=measures
            i=selected(measures)
            repair=(allnodes-{i}) if label=='expose_one' else {i}
            fixed=run(partial(blob,repair),save=label,portion='test')
            data['runs'][label].update(selected=i,vs_control=summary(fixed,base[m:]))
            persist(file,data)
    data['elapsed']=elapsed();data['complete']=True
    persist(file,data)
    return data
if __name__=='__main__':main(*sys.argv[1:])
