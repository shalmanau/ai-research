"""DA: verify a whole block with shared integer projections, split floating attention.
Restricted to standard attention blocks with no mask broadcast across the query dimension.
"""
from intsafe.prefix import rewrite_window,o,H,A,I,np
from collections import defaultdict
def ragged(code,k,head=True,aligned=False):
    model=o.load_model_from_string(code);g=model.graph
    before={s:i for i,op in enumerate(g.node) for s in op.output}
    init={p.name:p for p in g.initializer}
    consumers=defaultdict(list)
    for i,op in enumerate(g.node):
        for s in op.input:consumers[s].append(i)
    p='__da_';nodes=[];count=0;tails=0;skip=set();found={}
    assert not any(w.startswith(p) for op in g.node for w in [*op.input,*op.output])
    def num(key,x):
        key=p+key
        g.initializer.append(A.from_array(np.asarray(x,dtype='i8'),key))
        return key
    shape=num('ones',np.ones(k,dtype='i8'))
    axis={-1:num('col',[-1]),-2:num('row',[-2])};zero=num('first',[0])
    ends={t:num('end'+str(t),[t+1-k]) for t in range(k-1)}
    def emit(kind,args,out,**kw):
        nodes.append(H.make_node(kind,args,out,name=p+'op'+str(len(nodes)),**kw))
        return out[0]
    def split(src,key):
        arr=[key+str(j) for j in range(k)];emit('Split',[src,shape],arr,axis=-2);return arr
    def part(src,t,a,n):
        return src if t==k-1 else emit('Slice',[src,zero,ends[t],axis[a]],[n])
    def after(i,kind):
        nxt=consumers[g.node[i].output[0]]
        if len(nxt)==1 and g.node[nxt[0]].op_type==kind:return nxt[0]
        raise ValueError([i,g.node[i].name,kind,nxt])
    for i,op in enumerate(g.node):
        if op.op_type=='MatMul' and op.name.endswith('/self_attn/MatMul'):
            a=after(i,'Add');b=after(a,'Softmax');c=after(b,'MatMul')
            assert g.node[c].input[0]==g.node[b].output[0]
            m=next(z for z in g.node[a].input if z!=op.output[0])
            assert all(t.name!='axis' or t.i in (-1,3) for t in g.node[b].attribute)
            skip.update([i,a,b])
            q,kt=op.input;scales=None
            if aligned:
                # DC. Split before BOTH Mul and the final key transpose. This
                # preserves the optimization pattern, not just its real-valued formula.
                qm,km=[g.node[before[s]] for s in op.input]
                assert qm.op_type==km.op_type=='Mul'
                assert all(len(consumers[t])==1 for t in (q,kt,km.input[0]))
                tr=g.node[before[km.input[0]]]
                assert tr.op_type=='Transpose' and list(tr.attribute[0].ints)==[0,1,3,2]
                scales=(qm.input[1],km.input[1])
                assert all(t in init and A.to_array(init[t]).size==1 for t in scales)
                skip.update([before[q],before[kt],before[km.input[0]]])
                q,kt=qm.input[0],tr.input[0]
            found[c]=(q,kt,m,g.node[c].input[1],scales)
    for i,op in enumerate(g.node):
        if i in skip:continue
        key=p+str(i)+'.'
        if i in found:
            q,kt,mask,v,scales=found[i]
            rows=split(q,key+'q');mr=split(mask,key+'m')
            output=[]
            for j in range(k):
                stem=key+'slot'+str(j)+'.'
                query=rows[j]
                if not aligned:keys=part(kt,j,-1,stem+'kt')
                else:
                    raw=part(kt,j,-2,stem+'k')
                    kt0=emit('Transpose',[raw],[stem+'kt'],perm=[0,1,3,2])
                    keys=emit('Mul',[kt0,scales[1]],[stem+'scaled_k'])
                    query=emit('Mul',[query,scales[0]],[stem+'scaled_q'])
                bias=part(mr[j],j,-1,stem+'mask')
                vals=part(v,j,-2,stem+'v')
                prod=emit('MatMul',[query,keys],[stem+'score'])
                score=emit('Add',[prod,bias],[stem+'biased'])
                prob=emit('Softmax',[score],[stem+'p'],axis=-1)
                output.append(emit('MatMul',[prob,vals],[stem+'r']))
            emit('Concat',output,list(op.output),axis=-2);count+=1
        elif head and op.op_type=='MatMul' and op.output[0]=='logits':
            x,w=op.input;u=split(x,key+'r')
            out=[emit('MatMul',[s,w],[key+'c'+str(j)]) for j,s in enumerate(u)]
            emit('Concat',out,['logits'],axis=-2);tails+=1
        else:nodes.append(op)
    assert count>0 and (not head or tails==1)
    del g.node[:];g.node.extend(nodes)
    o.checker.check_model(model)
    return model.SerializeToString(),dict(attentions=count,heads=tails,graph_nodes=len(nodes))
