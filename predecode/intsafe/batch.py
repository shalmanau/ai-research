"""DL. Preserve complete requests as units of dynamic quantization.
One ONNX graph handles both prefill and subsequent one-token calls for B clients.
"""
import json,gzip,sys,time,random
from pathlib import Path
import numpy as np
import onnx as o
from onnx import helper as H,numpy_helper as A
from intsafe.decoder import inputs,cpu_meta,sha,state_hash,session,blank,rt
from intsafe.prefix import rewrite_window
from intsafe.decoder_staged import trim,write
def clients(blob,group=8):
    code,meta=rewrite_window(blob,group)
    m=o.load_model_from_string(code);del code
    g=m.graph;p='__cz.'
    ax=next(z for z in g.initializer if z.name==p+'axes')
    assert list(A.to_array(ax))==[0,1]
    ax.CopyFrom(A.from_array(np.asarray([0,1,2],dtype='i8'),p+'axes'))
    nodes=[];cuts=0;join=0;head=0
    for op in g.node:
        if op.name.startswith(p) and op.op_type in ('Split','Concat'):
            attr=next(q for q in op.attribute if q.name=='axis')
            if attr.i==-2:
                attr.i=0
                cuts+=int(op.op_type=='Split')
                join+=int(op.op_type=='Concat')
        if op.op_type=='MatMul' and op.output[0]=='logits':
            head+=1
            X=[p+f'row{j}.X' for j in range(group)];Y=[p+f'row{j}.Y' for j in range(group)]
            nodes.append(H.make_node('Split',[op.input[0],p+'blocks'],X,name=p+'cut',axis=0))
            for j in range(group):
                nodes.append(H.make_node('MatMul',[X[j],op.input[1]],[Y[j]],name=p+f'project{j}'))
            nodes.append(H.make_node('Concat',Y,['logits'],axis=0,name=p+'join'))
        else:nodes.append(op)
    assert cuts==join==meta['quantizers'] and head==1
    del g.node[:];g.node.extend(nodes)
    o.checker.check_model(m)
    result=m.SerializeToString()
    return result,dict(meta,layout='per-request',axes=[0,1,2],bytes=len(result))
def generate(net,cfg,tok,items,limit=16):
    eos=cfg['eos_token_id']
    if not isinstance(eos,list):eos=[eos]
    B=len(items);C={k:np.repeat(x,B,axis=0) for k,x in blank(net,cfg).items()}
    ids=np.asarray([r[:32] for _,r in items],dtype='i8')
    docs=[dict(document=int(key),ids_digest=sha(row.tobytes()),words=[],logits=[],kv=[]) for (key,_),row in zip(items,ids)]
    times=[]
    for j in range(limit):
        past=next(iter(C.values())).shape[2]
        n=ids.shape[1];total=past+n
        feed={'input_ids':ids,'position_ids':np.tile(np.arange(past,total,dtype='i8'),(B,1)),
              'attention_mask':np.ones((B,total),dtype='i8'),**C}
        t=time.perf_counter();z=net.run(None,feed);times.append(time.perf_counter()-t)
        d={k.name:x for k,x in zip(net.get_outputs(),z)}
        y=d.pop('logits')
        assert y.shape==(B,n,cfg['vocab_size']) and np.isfinite(y).all()
        before=C
        C={k.replace('present.','past_key_values.'):v for k,v in d.items()}
        assert all(v.shape[0]==B and v.shape[2]==total and np.array_equal(v[:,:,:past].view('u4'),before[k].view('u4')) for k,v in C.items())
        ids=y[:,-1].argmax(1).astype('i8')[:,None].copy()
        for b,row in enumerate(docs):
            row['words'].append(int(ids[b,0]))
            row['logits'].append(sha(y[b].tobytes()))
            row['kv'].append(state_hash({k:v[b:b+1,:,past:] for k,v in C.items()}))
    for row in docs:
        stop=next((k for k,i in enumerate(row['words']) if i in eos),limit)
        w=row['words'][:stop]
        row.update(stop=stop,visible=sha(tok.decode(w,skip_special_tokens=True).encode()),natural=sha(np.asarray(w,'<i4').tobytes()))
    return dict(times=times,docs=docs)
def run(dest,offset=0,n=8,root='cache/cq',limit=16,tag='smol'):
    offset,n,limit=int(offset),int(n),int(limit)
    B=8;G=n//B
    assert n%B==0 and (G==1 or G>=B)
    if root=='AUTO':root=None
    dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    assert tag in ('smol','qwen')
    model,cfg,tok,items,blob=inputs(tag,offset,n,root)
    main=session(blob,True,1)
    graph,meta=clients(blob)
    del blob;trim()
    fixed=session(graph,True,1);gh=sha(graph)
    del graph;trim()
    print('DL prepared',gh,clock(),flush=True)
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=model,aligned=gh,transform=meta,start=offset,n=n,group=B,
              tag=tag,setup=clock(),limit=limit,runs=[])
    if dest.exists():
        old=json.load(gzip.open(dest))
        for k in ('cpu','version','model','aligned','limit','start','n'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock();write(dest,data)
    def first(col):return [items[col*B+b] for b in range(B)]
    def latin(col):return [items[((col+b)%G)*B+b] for b in range(B)]
    modes=['serial','base','fixed']+(['base2','fixed2'] if G>1 else [])
    for j in range(G):
        if j<len(data['runs']):continue
        order=modes.copy();random.Random(117000+j).shuffle(order)
        row=dict(plan=order,index=j,arms={});d=row['arms']
        for k in order:
            if k=='serial':
                r=[generate(main,cfg,tok,[x],limit) for x in first(j)]
                d[k]=dict(times=[sum(z) for z in zip(*(q['times'] for q in r))],docs=[q['docs'][0] for q in r],individual=[v['times'] for v in r])
            else:d[k]=generate(fixed if k.startswith('fixed') else main,cfg,tok,latin(j) if k.endswith('2') else first(j),limit)
        data['runs'].append(row)
        checkpoint()
        def delta(k,field):return sum(u[field]!=v[field] for u,v in zip(d[k]['docs'],d['serial']['docs']))
        print('DL',j+1,'base / fixed',*[tuple(delta(k,name) for name in ('visible','logits','kv')) for k in ['base','fixed']],
            'times S,B,F',*[round(sum(d[k]['times']),3) for k in modes[:3]],clock(),flush=True)
    data['complete']=True;checkpoint();print('DL done',clock())
if __name__=='__main__':run(*sys.argv[1:])
