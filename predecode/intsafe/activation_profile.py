"""Observe uint8 inputs to the frozen signed projections on an exact host. No examples or activations exported."""
import sys,collections
from intsafe.runner import dataset,write
from intsafe.fused import open_session,sha,o,H,np
from intsafe.packing import weights
from intsafe.shift import choose,interval
from intsafe.transfer import cpu_meta
def profile(src,dst,stride=1):
    blob,info,ids,batches=src
    ref=open_session(blob,option=True)
    model=o.load_model_from_string(blob)
    nodes=collections.defaultdict(list)
    for i,op,w in weights(model):
        nodes[op.input[0]].append((i,w.shape[0],w.shape[1]))
    for name in nodes:
        model.graph.output.append(H.make_tensor_value_info(name,o.TensorProto.UINT8,None))
    session=open_session(model.SerializeToString(),option=True)
    del model
    changes=[];records=[]
    for j,b in enumerate(batches):
        if j%stride:continue
        row=session.run(None,b)
        truth=ref.run(None,b)[0]
        changes.append(dict(batch=j,max_drift=float(abs(row[0]-truth).max()),outputs=int(len(truth)),class_diff=int(np.sum(row[0].argmax(1)!=truth.argmax(1)))))
        for idx,(nm,ops) in enumerate(nodes.items()):
            x=row[1+idx].reshape(-1,ops[0][1])
            t=b['attention_mask'].reshape(-1) if len(x)==b['attention_mask'].size else np.ones(len(x),dtype=np.int64)
            assert all(x.shape[1]==k for _,k,_ in ops)
            for u in range(0,len(x),384):
                r=x[u:u+384];mask=t[u:u+384].astype(bool)
                flip,c,cost=choose(r)
                rect=interval(r)
                assert np.all(cost<=rect)
                p=r[:,::2].astype(np.int16)+r[:,1::2]
                atmin=np.minimum((p>256+2*r.min(1).astype(int)[:,None]).sum(1),
                        (p<254-2*(255-r.max(1).astype(int))[:,None]).sum(1))
                assert np.all(cost<=atmin)
                for valid in (True,False):
                    use=mask==valid
                    if not use.any():continue
                    rec=dict(batch=j,valid=valid,rows=int(use.sum()),ops=ops,
                        bytes=int(use.sum()*r.shape[1]),pair_min=int(cost[use].sum()),box_min=int(rect[use].sum()),
                        c_zero=int(((p>256)[use]).sum()),clamp0=int((r[use]>128).sum()),at_min=int(atmin[use].sum()),
                        perfect=int((cost[use]==0).sum()),perfect_box=int((rect[use]==0).sum()),flips=int(flip[use].sum()))
                    records.append(rec)
        print(j,len(records),changes[-1],flush=True)
    data=dict(info=info,ids=ids,host=cpu_meta(),sha=sha(blob),records=records,changes=changes,stride=stride)
    write(dst,data);report(data)
def report(data):
    for suffix in ('all','valid'):
        for multiplier in ('unique','node','product'):
            sums=collections.Counter()
            for r in data['records']:
                if suffix=='valid' and not r['valid']:continue
                scale={'unique':1,'node':len(r['ops']),'product':sum(n for i,k,n in r['ops'])}[multiplier]
                sums.update({k:v*scale for k,v in r.items() if k not in ('ops','batch','valid')})
            print(suffix,multiplier,'cells',sums['bytes'],'rows',sums['rows'],
              {k:round(100*v/sums['rows' if k.startswith('perfect') or k=='flips' else 'bytes'],5)
                 for k,v in sums.items() if k not in ('bytes','rows')})
    print('instrumentation drift',max(q['max_drift'] for q in data['changes']),sum(q['class_diff'] for q in data['changes']))
if __name__=='__main__':profile(dataset(),sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1)
