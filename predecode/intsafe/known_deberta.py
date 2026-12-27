"""Extension specific to the trusted, hash-pinned DeBERTa file with ONNX If nodes.
Keep the original initializers in case any nested graph captures one by name.
Only rewrite the top-level static projections. The standalone auditor stays strict.
"""
from pathlib import Path
import numpy as np
from intsafe.transfer import o,A,sha,weights
def sort_outer(m):
    # The published order omits the capture edge of an If. ORT can resolve
    # it automatically, while onnx.checker requires an explicit topological order.
    def needs(op):
        use=set(filter(bool,op.input))
        for a in op.attribute:
            for g in ([a.g] if a.type==o.AttributeProto.GRAPH else list(a.graphs)):
                local={h.name for h in list(g.input)+list(g.initializer)}
                local.update(y for t in g.node for y in t.output)
                for inner in g.node:use.update(needs(inner)-local)
        return use
    g=m.graph;done={i.name for i in list(g.input)+list(g.initializer)}
    stack=[(t,needs(t)) for t in g.node]
    order=[]
    while stack:
        wait=[]
        for t,req in stack:
            if req<=done:
                order.append(t);done.update(t.output)
            else:wait.append((t,req))
        if len(wait)==len(stack):raise ValueError('unsatisfied nested input')
        stack=wait
    del g.node[:];g.node.extend(order)
    o.checker.check_model(m)
    return m
def widen(blob):
    if sha(blob)!='a1da6815c8da542d16381c7d84892d409b4b6604d655bb3054ecb15dd8714e6e':
        raise ValueError('only the pinned graph')
    m=o.load_model_from_string(blob)
    nodes=list(weights(m))
    assert len(nodes)==38
    for i,op,w in nodes:
        b=np.ascontiguousarray((w.astype('i2')+128).astype('u1'))
        assert np.array_equal(b.astype('i2')-128,w)
        name='__rte_u8_'+str(i)
        z=name+'_zero'
        m.graph.initializer.extend([A.from_array(b,name),A.from_array(np.full(w.shape[1],128,dtype='u1'),z)])
        op.input[1]=name
        if len(op.input)==3:op.input.append(z)
        else:op.input[3]=z
    sort_outer(m)
    return dict(mats=len(nodes),treatment='same coefficient, retain original constants'),m.SerializeToString()
def main(out):
    from intsafe import channel_audit,zero_graph,runner
    channel_audit.main(out,'rte_deberta')
    def specific(name,blob,so,cache):
        if name=='unsigned':
            r,code=widen(blob)
            return code,None,False,r
        return zero_graph.alternate(name,sort_outer(o.load_model_from_string(blob)).SerializeToString(),so,cache)
    model=zero_graph.transfer('rte_deberta')
    runner.evaluate(Path(out)/'cv-deberta.json.gz',None,model,2,['ordinary','flag','unsigned','control','subtract'],
                    alternate=specific,tag='rte',seed=33289)
if __name__=='__main__':
    import sys
    main(sys.argv[1])
