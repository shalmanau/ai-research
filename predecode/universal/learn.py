"""Optimize the same learned rule entirely on fresh random matrices."""
from recur import *
from randomgraph import make
import sys,numpy as np,time,json,os
from pathlib import Path
def metrics(p,v):
    sel=v>=0
    i,j=t.where(sel)
    idx=v[sel]
    a=p[i,j,idx]
    loss=-a.clamp(min=1.e-18).log().mean()
    hits=((p.argmax(2)[i,j]==idx).float().mean()+(p.argmax(1)[i,idx]==j).float().mean())*.5
    return loss,hits
def run(seed=317,steps=1800,width=24,dev='cpu',root=Path('data/random'),bs=2,detach=True):
    rng=np.random.default_rng(seed)
    t.manual_seed(seed)
    out=root/f'{seed}'
    out.mkdir(exist_ok=True,parents=True)
    net=Exchange(width).to(dev)
    print('parameters',sum(p.numel() for p in net.parameters()),flush=True)
    optim=t.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01,betas=(.9,.98),foreach=True)
    start=time.monotonic();history=[];records=[]
    for step in range(1,steps+1):
        n=int(rng.choice([48,64,80,96]))
        iters=int(rng.integers(2,8))
        data,target=make(rng,n,bs,dev)
        rate=.004*min(step/50,1)*(.2+.8*math.cos(math.pi*step/(steps*2))**2)
        for group in optim.param_groups:group['lr']=rate
        optim.zero_grad(set_to_none=True)
        seq=net(*data,steps=iters,detach=detach,history=True)
        m=[metrics(p,target) for p in seq]
        loss=sum(c for c,d in m)/len(m)
        loss.backward()
        gn=t.nn.utils.clip_grad_norm_(net.parameters(),5.)
        optim.step()
        assert t.isfinite(loss)
        history.append([float(loss.detach()),float(m[0][1]),float(m[-1][1]),float(gn)])
        if step%50==0 or step in [1,5,20,steps]:
            dt=time.monotonic()-start
            vals=np.mean(history,0);history=[]
            records.append(dict(step=step,val=vals.tolist(),elapsed=dt,temp=net.temp.detach().cpu().tolist()))
            print(step,*vals.round(4),round(dt,2),net.temp.detach().cpu().numpy().round(3),flush=True)
        if step in [150,300,600,900,1200,1800,3000,steps]:
            t.save(dict(seed=seed,step=step,width=width,state=net.state_dict(),records=records,detach=detach),out/f'{step}.pt')
            (out/'training.json').write_text(json.dumps(records,indent=2))
    return net
if __name__=='__main__':
    t.set_num_threads(1)
    run(*map(int,sys.argv[1:]))
