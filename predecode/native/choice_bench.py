"""BL. Paired CBT scoring on full continuations and on partial cloze continuations."""
from choicepath import *
from knob_curve import dial
from knob import set_value
import time,os
def modes(m,paths):
    raw=dict(paths.forward(m,10,steps=(6,7,8,9,10)))
    for k in sorted(raw):yield f'raw@{k}',raw[k]
    yield 'extrap@9',2*raw[9]-raw[8]
    yield 'extrap@8',2*raw[8]-raw[7]
    h=dict(paths.forward(m,8,lead=2,steps=(8,)))
    yield 'lead@8',h[8]
    for key,v,depths in [('az',-24.,(7,8,9)),('noise',-36.,(8,))]:
        op=dial(v);set_value(m,op)
        try:
            for k,x in paths.forward(m,max(depths),steps=depths):yield key+'@'+str(k),x
        finally:set_value(m,op,True)
def blocks(part,split='test',count=None):
    """Connect passages sharing any 40+ character sentence, including nonadjacent repetitions."""
    raw=items(part+'_'+split)[:count]
    anchors={};parent=list(range(len(raw)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,r in enumerate(raw):
        for s in r['sentences']:
            text=' '.join(s.casefold().split())
            if len(text)<40:continue
            u=root(i);v=root(anchors.setdefault(text,i))
            if u!=v:parent[max(u,v)]=min(u,v)
    return [root(i) for i in range(len(raw))]
def pack(out,rows,labels,vals,plan,bl):
    ix=np.argsort([r.idx for r in rows])
    assert np.array_equal(np.arange(len(rows)),np.array([r.idx for r in rows])[ix])
    data=np.concatenate(vals,axis=1)[:,ix]
    assert data.shape==(len(labels),len(rows),10,5) and np.isfinite(data).all()
    z=dict(methods=labels,score=data.astype('f'),digest=plan['digest'],overlap=bl)
    for k in ('idx','group','answer','freq','last','length'):
        z[k]=np.array([getattr(r,k) for r in rows])[ix]
    z['prefix']=np.array([len(r.inputs) for r in rows])[ix]
    z['trailer']=np.array([len(r.targets[0])-r.length[0] for r in rows])[ix]
    out=Path(out)
    with out.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**z)
    out.with_suffix('.tmp').replace(out)
@t.inference_mode()
def run(dest,dev,part,contract=None,quick=False):
    if dev.startswith('cuda'):t.cuda.set_device(dev)
    net=Llama(dev)
    split='validation' if quick else 'test'
    data=cbt(net.tok,part,split,1 if quick else None)
    if quick:
        for e in data:
            e.inputs=e.inputs[-15:]
            for j in range(len(e.targets)):e.targets[j]=e.targets[j][:e.length[j]+1]
    contract_actual=profile(data)
    if contract is not None:assert contract[part]==contract_actual
    print(part,dev,contract_actual,flush=True)
    metagroups=blocks(part,split,len(data))
    ordered=[];collection=[];tic=time.monotonic()
    for b,batch in enumerate(batches(data,2000)):
        tree=Paths(batch,dev)
        v=[];names=[]
        for k,h in modes(net,tree):
            names.append(k);v.append(tree.score(net,h))
        if not b:labels=names
        assert names==labels
        collection.append(np.stack(v))
        ordered.extend(batch)
        if b%30==0:print(part,len(ordered),'of',len(data),'elapsed',round(time.monotonic()-tic,3),flush=True)
    pack(Path(dest)/(part+'.npz'),ordered,labels,collection,contract_actual,metagroups)
    print('finished',part,len(data),'elapsed',time.monotonic()-tic,flush=True)
if __name__=='__main__':
    t.set_num_threads(1)
    target=Path('cache/bl-smoke');target.mkdir(parents=True,exist_ok=True)
    run(target,'cpu','NE',quick=True)
