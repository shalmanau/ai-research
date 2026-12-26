"""BJ. Store development *positions* locally for readout comparison. No hidden states leave the work directory."""
from wordsources import *
from llama import Llama,t
import time,sys
def trace(m,batch,depths):
    v,pos,past,truth=encode(batch)
    u=t.as_tensor(v,dtype=t.long,device=m.dev)
    ix=t.as_tensor(pos,dtype=t.long,device=m.dev)
    h=m.enter(u)[0]
    hidden=[]
    for j in range(1,max(depths)+1):
        h=m.step(h,None,j-1)
        if j in depths:hidden.append(h.flatten(0,1).index_select(0,ix))
    return t.stack(hidden),past,truth
@t.inference_mode()
def prepare(count=256,budget=512):
    t.set_num_threads(1)
    root=Path('cache/wordpath');root.mkdir(exist_ok=True,parents=True)
    m=Llama();examples=build(m.tok,'lambada',count)
    depths=[1,6,7,8,9,10]
    tic=time.perf_counter();seen=0
    for i,batch in enumerate(groups(examples,budget)):
        target=root/f'dev-{count}-{budget}-{i}.npz'
        if not target.exists():
            x,ctx,y=trace(m,batch,depths)
            assert t.isfinite(x).all()
            tmp=target.with_suffix('.part')
            with tmp.open('wb') as f:np.savez(f,index=[e.i for e in batch],depths=depths,x=x.cpu().numpy())
            tmp.rename(target)
        seen+=len(batch)
        print(i,seen,'/',count,round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__':prepare(*map(int,sys.argv[1:]))
