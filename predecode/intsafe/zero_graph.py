"""CV. An appended quantized zero at the same reduction node measures the additive offset.
Use an auxiliary operation graph for the lab. This method is not algebraically exact on all inputs.
"""
from pathlib import Path
import numpy as np
import sys,time,gc,os,json
from intsafe import runner
from intsafe.transfer import o,H,A,sha,weights
from intsafe.doctor import inspect_model,probe
from intsafe.combined import transfer

def change(blob,subtract):
    graph=o.load_model_from_string(blob)
    g=graph.graph
    pos={i:w.shape for i,op,w in weights(graph)}
    assert pos and min(o.version for o in graph.opset_import if o.domain in ('','ai.onnx'))>=11
    used={v for t in g.node for v in [*t.input,*t.output]}|{c.name for c in g.initializer}
    prefix='__cv_'
    assert not any(n.startswith(prefix) for n in used)
    output=[]
    def constant(name,val):
        tag=prefix+name
        g.initializer.append(A.from_array(np.array([val],np.int64),tag))
        return tag
    axis=constant('axis',-2)
    zero=constant('start',0);one=constant('one',1);neg=constant('end',-1)
    if subtract:maxint=constant('limit',np.iinfo(np.int64).max)
    for i,op in enumerate(g.node):
        if i not in pos:output.append(op);continue
        assert op.domain in ('','ai.onnx') and len(op.input)>=3 and op.input[2]
        head=prefix+str(i)+'_'
        def step(name,args,dst,**kwargs):
            tx=head+dst
            output.append(H.make_node(name,args,[tx],name=tx,**kwargs))
            return tx
        x=op.input[0];z=op.input[2]
        # Supports rank 2 and higher without assuming a fixed batch or sequence length.
        a=step('Slice',[x,zero,one,axis],'row')
        extent=step('Shape',[a],'shape')
        row=step('Expand',[z,extent],'zero')
        padded=step('Concat',[x,row],'added',axis=-2)
        product=step('MatMulInteger',[padded,*op.input[1:]],'mm')
        if subtract:
            real=step('Slice',[product,zero,neg,axis],'kept')
            shift=step('Slice',[product,neg,maxint,axis],'offset')
            output.append(H.make_node('Sub',[real,shift],list(op.output),name=head+'correct'))
        else:
            output.append(H.make_node('Slice',[product,zero,neg,axis],list(op.output),name=head+'keep'))
    del g.node[:];g.node.extend(output)
    o.checker.check_model(graph)
    result=graph.SerializeToString()
    return result,dict(mats=len(pos),changed=bool(subtract),nodes=len(output),bytes=len(result))
def alternate(name,blob,so,cache):
    if name=='unsigned':
        r,code=inspect_model(blob,True)
        r['mats']=r['eligible'];del r['entries']
    elif name in ('control','subtract'):
        code,r=change(blob,name=='subtract')
    else:raise KeyError(name)
    return code,None,False,r
def main(out,smoke=False):
    st=time.monotonic();root=Path(out).resolve()
    root.mkdir(exist_ok=True,parents=True)
    (root/'cv-probe.json').write_text(json.dumps(probe(),indent=2))
    names=['ordinary','flag','unsigned','control','subtract']
    for i,(tag,model,count) in enumerate([('rte',None,4),('qnli','qnli_electra',2),('deberta','rte_deberta',2)]):
        print('task',tag,round(time.monotonic()-st,2),flush=True)
        if smoke and i:break
        data=runner.dataset() if i==0 else transfer(model)
        if smoke:data=(data[0],data[1],data[2][:6],data[3][:1])
        runner.evaluate(root/f'cv-{tag}.json.gz',None,data,1 if smoke else count,names,
                        alternate=alternate,tag='rte' if tag=='deberta' else tag,seed=33287+i)
        del data;gc.collect()
    print('elapsed',time.monotonic()-st,flush=True)
if __name__=='__main__':main(sys.argv[1],len(sys.argv)>2)
