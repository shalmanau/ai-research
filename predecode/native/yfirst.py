"""Replication on autonomous position-zero dynamics."""
from family import *
from short import *
def first_ids(seed=896211,n=256,V=128000):
    vocab=np.arange(V)
    if V==128000:
        used=np.random.default_rng(32858).choice(V,64,replace=False)
        vocab=np.setdiff1d(vocab,used)
    return np.random.default_rng(seed).choice(vocab,n,replace=False)
def scalegrid(m,tokens,start,end,scale=(.5,1.,2.)):
    arr=t.as_tensor(tokens[:,None],dtype=t.long,device=m.dev)
    h,anchor=m.enter(arr)
    before=[h]
    for i in range(start):
        h=m.step(h,anchor,i)
        before.append(h)
    q=t.as_tensor(scale,device=m.dev,dtype=t.float32)
    h=(h[None]*q[:,None,None,None]).flatten(0,1)
    anchor=anchor.repeat(len(q),1,1)
    pre=t.stack(before).squeeze(2)
    L=[mag(h)];C=[];R=[];V=[h.mean(1).reshape(len(q),len(arr),-1).mean(1)]
    for i in range(start,end):
        z=m.step(h,anchor,i)
        C.append(F.cosine_similarity(h,z,-1));L.append(mag(z))
        R.append(dot(z-h,h)/mag(h).clamp(min=1e-10))
        V.append(z.mean(1).reshape(len(q),len(arr),-1).mean(1))
        h=z
    group=lambda a:t.stack(a).view(len(a),len(q),len(tokens)).cpu().numpy()
    return dict(pre=mag(pre).cpu().numpy(),length=group(L),cos=group(C),radius=group(R),
                pre_mean=pre.mean(1).cpu().numpy(),zmean=t.stack(V).cpu().numpy(),
                energy_mean=pre.square().sum(-1).mean(1).cpu().numpy(),scale=np.asarray(scale),token=tokens,start=start,end=end,L=m.L)
def stats(data):
    start,end=data['start'],data['end']
    nl=data['length'];co=data['cos']
    target=data['pre'][-1]*.08
    angle=co.argmin(0)+start+1
    minimum=nl.argmin(0)+start
    event=np.where(nl<target[None,None,:],np.arange(start,end+1)[:,None,None],end+1).min(0)
    # Last id in the batch is reserved for an illustrative special token.
    n=angle.shape[-1]-1
    for j,factor in enumerate(data['scale']):
        a=angle[j,:n];b=minimum[j,:n];c=event[j,:n]
        yield dict(alpha=factor,start=start,end=end,n=n,median_bend=np.median(a),median_min=np.median(b),
            median_event=np.median(c),median_cos=np.median(co[:,j,:n].min(0)),
            length_start=np.median(nl[0,j,:n]),length_end=np.median(nl[-1,j,:n]),length_min=np.median(nl[:,j,:n].min(0)),
            event_fraction=float((c<=end).mean()),later=float((a>angle[1,:n]).mean()),earlier=float((a<angle[1,:n]).mean()),
            agreement=float((a==np.median(a)).mean()),bos_bend=angle[j,-1],bos_min=minimum[j,-1],bos_event=event[j,-1])
def describe(m,dest,ids):
    start=m.L//2
    end=m.L if getattr(m,'tied',True)==False else 2*m.L
    print(m.tag,'device',m.dev,'loops',m.L,flush=True)
    data=scalegrid(m,ids,start,end)
    assert all(np.isfinite(v).all() for v in data.values())
    np.savez_compressed(dest/(m.tag+'.npz'),**data)
    for row in stats(data):
        print(m.tag,row['alpha'],row['median_bend'],round(row['median_cos'],5),row['median_event'],
              round(float(row['length_start']),2),flush=True)
        yield dict(model=m.tag,lead=m.lead,core=m.core,tail=m.tail,L=m.L,**row)
@t.inference_mode()
def run(dest,dev='cpu',tags=None,n=256):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    if tags is None:tags=['2x10','0_1x19_1','1_1x19_0','0_2x9_2','1_2x9_1','2_2x9_0','4x5','1B-Nonloop']+[k for k in REVISIONS if k not in ['2x10','0_1x19_1','1_1x19_0','0_2x9_2','1_2x9_1','2_2x9_0','4x5','1B-Nonloop']]
    table=[];tic=time.monotonic()
    for tag in tags:
        path=BASE/REVISIONS[tag][0].split('/')[1]/REVISIONS[tag][-1]
        new=not path.exists()
        m=BaseLoop(tag,dev,readout=False)
        table.extend(describe(m,dest,np.r_[first_ids(n=n),128000]))
        record(dest,table)
        del m;gc.collect()
        if new and os.getenv('PURGE_TEMP')=='1':path.unlink()
        print('finished',tag,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':t.set_num_threads(1);run('reports/native/ydev',tags=['2x10'],n=3)
