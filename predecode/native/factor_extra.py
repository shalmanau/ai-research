"""BM blind readout. A random permutation of the four rows per group precedes decoding."""
from bk_blind import blind
import numpy as np,torch as t
from pathlib import Path
import hashlib,json
def evaluate(z,bank,rng):
    group=np.stack([rng.permutation(4) for _ in range(len(z))])
    i=t.arange(len(z),device=z.device)
    order=t.as_tensor(group,device=z.device)
    inverse=order.argsort(1)
    pool=z.index_select(2,bank)
    y=z.double()
    y=y-y.mean(-1,True)
    gram=(y@y.mT).cpu().numpy()
    def recover(x):
        labels,pred=blind(x[i[:,None],order])
        before=pred.gather(2,inverse[:,None].expand_as(pred))
        return labels,before
    labels,ids=recover(z)
    codes,p=recover(pool)
    assert labels==codes
    narrow=t.where(p<0,-1,bank[p.clamp_min(0)])
    return labels,pool.cpu().float().numpy(),gram,ids.int().cpu().numpy(),narrow.int().cpu().numpy(),group.astype('i1')
def save_extra(dest,tag,keys,inv,labels,vals):
    bands,gram,full,small,order=[np.concatenate(values,axis=1)[:,inv] for values in zip(*vals)]
    assert np.isfinite(bands).all() and np.isfinite(gram).all()
    assert bands.shape[:3]==(len(keys),len(inv),4)
    assert full.shape==small.shape==(len(keys),len(inv),len(labels),4)
    assert gram.shape==(len(keys),len(inv),4,4)
    assert np.all(np.sort(order,axis=-1)==np.arange(4))
    np.savez_compressed(dest/(tag+'-blind.npz'),methods=keys,labels=labels,gram=gram,pred=full,restricted=small,row_permutation=order)
    files={}
    for i,arr in enumerate(bands):
        file=dest/(tag+f'-pool-{i:02d}.npz')
        np.savez_compressed(file,method=keys[i],logits=arr)
        files[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
    (dest/(tag+'-pool.json')).write_text(json.dumps(files,indent=2))
    print(tag,'pool sizes',bands.shape,'gram',gram.shape,'blind',full.shape,flush=True)
