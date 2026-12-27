"""DM. Held-out 2x2 experiment. Both partial graphs differ only in the final FP projection from their full counterparts."""
import random,json,time,gzip
from pathlib import Path
import numpy as np
import onnx as o
from onnx import numpy_helper as A,helper as H
from intsafe.batch import clients,generate,inputs,cpu_meta,sha,session,rt,write,trim
def cross(blob,split_head):
    m=o.load_model_from_string(blob)
    g=m.graph;p='__cz.'
    if split_head:
        ops=[q for q in g.node if q.op_type=='MatMul' and q.output[0]=='logits']
        assert len(ops)==1
        left,right=ops[0].input
        keep=[x for x in g.node if x.output[0]!='logits']
        X=[p+f'row{j}.X' for j in range(8)];Y=[p+f'row{j}.Y' for j in range(8)]
        g.initializer.append(A.from_array(np.ones(8,dtype='i8'),p+'blocks'))
        keep.append(H.make_node('Split',[left,p+'blocks'],X,name=p+'cut',axis=0))
        keep.extend(H.make_node('MatMul',[X[j],right],[Y[j]],name=p+f'project{j}') for j in range(8))
        keep.append(H.make_node('Concat',Y,['logits'],axis=0,name=p+'join'))
    else:
        names={p+'cut',p+'join'}|{p+f'project{j}' for j in range(8)}
        cut={q.name:q for q in g.node if q.name in names}
        assert set(cut)==names
        left=cut[p+'cut'].input[0];right=cut[p+'project0'].input[1]
        assert all(cut[p+f'project{j}'].input[1]==right for j in range(8))
        keep=[t for t in g.node if t.name not in names]
        keep.append(H.make_node('MatMul',[left,right],['logits'],name='/lm_head/MatMul'))
    del g.node[:];g.node.extend(keep)
    o.checker.check_model(m)
    return m.SerializeToString()
def run(dest='data/dmlocal/dm-smol.json.gz',root='cache/cq'):
    from sys import argv
    if root=='AUTO':root=None
    dest=Path(dest);dest.parent.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    def clock():return round(time.monotonic()-t0,5)
    model,cfg,tok,items,blob=inputs('smol',832,64,root)
    graphs={};nets={}
    for k in ('base','head','fixed','local'):
        if k=='base':b=blob
        if k=='head':b=cross(blob,True)
        if k=='fixed':
            blob,meta=clients(blob)
            trim()
            b=blob
        if k=='local':b=cross(blob,False)
        nets[k]=session(b,True,1);graphs[k]=sha(b);del b;trim()
        print('DM graph',k,graphs[k],clock(),flush=True)
    del blob;trim()
    data=dict(complete=False,cpu=cpu_meta(),version=rt.__version__,threads=1,precise=True,
              model=model,aligned=graphs['fixed'],transform=meta,graphs=graphs,start=832,n=64,group=8,
              tag='smol',setup=clock(),limit=16,runs=[])
    if dest.exists():
        old=json.load(gzip.open(dest))
        for k in ('cpu','version','model','aligned','limit','start','n','graphs'):assert old[k]==data[k]
        data['runs']=old['runs']
    def checkpoint():
        data['seconds']=clock();write(dest,data)
    def first(col):return [items[col*8+b] for b in range(8)]
    def latin(col):return [items[((col+b)%8)*8+b] for b in range(8)]
    modes=['serial']+[k+t for k in nets for t in ('','2')]
    for j in range(8):
        if j<len(data['runs']):continue
        order=modes.copy();random.Random(118000+j).shuffle(order)
        row=dict(plan=order,index=j,arms={});d=row['arms']
        for k in order:
            if k=='serial':
                r=[generate(nets['base'],cfg,tok,[x],16) for x in first(j)]
                d[k]=dict(times=[sum(z) for z in zip(*(q['times'] for q in r))],docs=[q['docs'][0] for q in r],individual=[v['times'] for v in r])
            else:d[k]=generate(nets[k.rstrip('2')],cfg,tok,latin(j) if k.endswith('2') else first(j),16)
        data['runs'].append(row)
        checkpoint()
        def delta(k,field):return sum(u[field]!=v[field] for u,v in zip(d[k]['docs'],d['serial']['docs']))
        print('DM',j+1,'base / head / local / fixed',*[tuple(delta(k,name) for name in ('visible','logits','kv')) for k in ['base','head','local','fixed']],
            'times S,B,H,L,F',*[round(sum(d[k]['times']),3) for k in ['serial','base','head','local','fixed']],clock(),flush=True)
    data['complete']=True;checkpoint();print('DM done',clock())
if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
