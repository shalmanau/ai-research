"""Measure time to the same angular surface in the full isolated first-row recurrence."""
from single import *
from flow import crossing
import csv
@t.inference_mode()
def measure(dev='cpu',dest='reports/native/flow',n=8):
    base=Path(dest);base.mkdir(exist_ok=True,parents=True)
    seed=247544
    ids=np.random.default_rng(seed).choice(128000,n,replace=False)
    m=First(dev)
    initial=m.enter(ids)
    for i in range(5):initial=m.advance(initial)
    tic=time.monotonic()
    output={};table=[]
    for q in (1,2,4,8):
        x=initial*q;init=x
        norms=[mag(x)];ang=[t.ones(len(x),device=dev)];local=[]
        for j in range(16*q):
            y=m.advance(x)
            norms.append(mag(y))
            ang.append(F.cosine_similarity(init,y,dim=-1))
            local.append(F.cosine_similarity(x,y,dim=-1))
            x=y
        D=t.stack(norms).double().cpu().numpy()
        C=t.stack(ang).double().cpu().numpy()
        L=t.stack(local).double().cpu().numpy()
        output[f'norm_{q}']=D;output[f'cos_{q}']=C;output[f'local_{q}']=L
        t0=np.arange(len(D))/q
        for i,k in enumerate(ids):
            r=D[:,i]/D[0,i]
            table.append(dict(q=q,token=int(k),seed=seed,angle45=crossing(t0,C[:,i],math.sqrt(.5)),
                            quarter=crossing(t0,r,.25),min_rel=r.min(),min_time=t0[r.argmin()],
                            largest_turn=t0[1+L[:,i].argmin()],turn_deg=np.arccos(L[:,i].min().clip(-1,1))*180/np.pi))
        record(base,table)
        np.savez_compressed(base/'paths.npz',ids=ids,**output)
        print(q,[(key,round(float(np.median([r[key] for r in table if r['q']==q])),6))
             for key in ('angle45','quarter','min_rel','min_time','largest_turn','turn_deg')],round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':t.set_num_threads(1);measure()
