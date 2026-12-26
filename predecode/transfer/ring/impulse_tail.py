"""Frozen aliases and alternative clocks on a fresh uniform sample of vocabulary IDs."""
from impulse_model import *
from impulse_equivalence import EQUIV,ANCHORS,committed,op
from impulse_pick import score
TAIL=OUT/'tail'
def sample():
    excluded=set()
    for seed,n in ((711043,6),(711044,6),(711045,6),(711803,192),(711733,24),(711804,24),(712616,24)):
        excluded.update(np.random.default_rng(seed).choice(128000,n,replace=False))
    assert 112133 in excluded
    pool=np.random.default_rng(712734).permutation(128000)
    selected=np.array([i for i in pool if i not in excluded][:1024]+[112133],dtype=np.int64)
    assert len(set(selected))==1025
    return selected

def choices():
    with (OUT/'muon/weighted-choice.json').open() as f:z=json.load(f)['proposal']
    acts={'weighted':Edit(**{k:z['weighted'][k] for k in ('j','row','col','before','after')})}
    alt={}
    for tag in ANCHORS:
        e,group=committed(tag)
        acts[tag]=e
        alt[tag]={str(r['index']):op(r) for r in group if r['index']<4 and r['method']=='analytic'}
        assert len(alt[tag])==4
    assert {(e.j,e.row) for e in [*acts.values(),*alt['auto'].values(),*alt['pilot'].values()]}=={(0,3051)}
    return acts,alt

def waveform(tape,k):
    return tape['x'][:k,0].double()*tape['gate'][:k,0,:,3051,None].double()

@t.inference_mode()
def run():
    TAIL.mkdir(exist_ok=True,parents=True)
    m=Core('muon')
    ids=sample()
    acts,alt=choices()
    summary={tag:t.zeros(2,m.D,dtype=t.float64) for tag in ANCHORS}
    head=[];details=[];tic=time.perf_counter()
    for start in range(0,len(ids),128):
        batch=ids[start:start+128];n=len(batch)
        valid=len(batch)-int(start+n==len(ids))
        h=m.enter(batch)
        _,base,tape=m.single(h,m.L,trace=True)
        ff=waveform(tape,m.k)
        mag=tape['h'][:m.a,0].norm(dim=-1).clamp_min(1.e-20)
        dnorm=m.blocks[0]['down'][:,3051].norm()
        del tape
        for tag,e in acts.items():
            m.apply(e);_,v,s=m.single(h,m.k,trace=tag in ANCHORS);m.apply(e,undo=True)
            a,b=score(m,v[None],base)
            guide=(abs(e.delta)*ff[:m.a,:,e.col].abs()*dnorm/mag).amax(0)
            for i,ident in enumerate(batch):
                head.append(dict(tag=tag,id=ident,held=int(i<valid),signal=float(a[0,i]),early=float(b[0,i]),
                                 loss=float(a[0,i]+b[0,i]),guide=float(guide[i])))
            if tag not in ANCHORS:continue
            f=waveform(s,m.k)
            del s
            if valid:
                active=f[:,:valid]
                summary[tag][0]+=active.square().sum((0,1))
                summary[tag][1]+=(active*active[:,:,e.col,None]).sum((0,1))
            den=(base[:,:m.k].double()-v.double()).square().sum((1,2))
            assert (den>0).all()
            target=e.delta*ff[:,:,e.col]
            power=target.square().sum(0).clamp_min(1.e-20)
            ftarget=e.delta*f[:,:,e.col]
            for i0,change in alt[tag].items():
                m.apply(change);_,val,_s=m.single(h,m.k);m.apply(change,undo=True)
                num=(val.double()-v.double()).square().sum((1,2))
                rho=(ff[:,:,change.col]*change.delta-target).square().sum(0)/power
                res=(f[:,:,change.col]*change.delta-ftarget).square().sum(0)
                for i,ident in enumerate(batch):
                    details.append(dict(anchor=tag,index=i0,col=change.col,id=ident,held=int(i<valid),
                                  num=float(num[i]),den=float(den[i]),ratio=float(num[i]/den[i]),
                                  rho=float(rho[i]),local_num=float(res[i]),local_den=float(ftarget[:,i].square().sum())))
            del f
        print(start+n,'/ 1025 elapsed',round(time.perf_counter()-tic,2),flush=True)
    write(head,TAIL/'steps.csv')
    write(details,TAIL/'rows.csv')
    local=[]
    for tag in ANCHORS:
        e=acts[tag]
        u,v=summary[tag]
        assert u.min()>0 and u[e.col]==v[e.col]
        for c in range(m.D):
            local.append(dict(anchor=tag,col=c,square=float(u[c]),cross=float(v[c])))
    write(local,TAIL/'moments.csv')
    files=['steps.csv','rows.csv','moments.csv']
    dump(dict(acts={k:asdict(e) for k,e in acts.items()},aliases={tag:{i:asdict(v) for i,v in group.items()}
              for tag,group in alt.items()},pin=m.pin,hashes={file:sha(TAIL/file) for file in files}),TAIL/'config.json')
if __name__=='__main__':run()
