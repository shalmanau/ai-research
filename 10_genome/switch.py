"""Exploratory test: alter only the last two generations of an already trained DNA."""
from experiment import dataset, fit, SETS, SEEDS, DIRECTIONS, ROOT, N
import numpy as np
import pandas as pd
import torch

@torch.no_grad()
def intervention(net,variant,rng):
    # All conditions share the SAME network and exactly the same state on 8x8.
    state=net.grow(3)
    for t in (3,4):
        side=2**t
        parent=state[:,None,:].expand(-1,4,-1)
        raw=net.program(torch.cat([parent,DIRECTIONS.expand(len(parent),4,2)],-1))
        centered=raw-raw.mean(1,keepdim=True)
        if variant=='conserve':
            delta=centered
        elif variant=='skip':
            delta=raw
        elif variant=='matched':
            # Fix the norm of changes of the 24 outgoing weights, all four children together.
            transform=net.transmit.weight.T
            energy=lambda x:(x@transform).norm(dim=(1,2),keepdim=True)
            delta=raw*energy(centered)/energy(raw).clamp_min(1.e-10)
            torch.testing.assert_close(energy(delta),energy(centered),atol=1.e-5,rtol=1.e-5)
        elif variant=='shuffle':
            idx=torch.rand(centered.shape[:2],generator=rng).argsort(1)
            delta=centered[torch.arange(len(state))[:,None],idx]
        elif variant=='smaller':
            delta=.65**(t-2)*centered
        else:
            raise ValueError(variant)
        state=(parent+delta).reshape(side,side,2,2,N).transpose(1,2).reshape(-1,N)
    return net.transmit(state)

def run_switch():
    rows=[]
    source=pd.read_csv(ROOT/'runs.csv')
    for name in SETS:
        x,y,test,a=dataset(name)
        for seed in SEEDS:
            net=fit('conserve',seed,x,y)
            gen=torch.Generator().manual_seed(seed+9200)
            ref=source.query("dataset==@name and seed==@seed and mode=='conserve'").iloc[0].acc32
            with torch.no_grad():
                for variant in ['conserve','skip','matched','smaller','shuffle']:
                    for rep in range(8 if variant=='shuffle' else 1):
                        scores=net(test[5],intervention(net,variant,gen))
                        acc=(scores.argmax(1)==a).double().mean().item()
                        if variant=='conserve':assert abs(acc-ref)<1.e-10
                        rows.append(dict(dataset=name,seed=seed,variant=variant,repeat=rep,accuracy=acc))
    d=pd.DataFrame(rows)
    d.to_csv(ROOT/'switch.csv',index=False)
    return d

def summarize_switch(d):
    t=d.groupby(['dataset','seed','variant']).accuracy.mean().unstack()
    rows=[]
    for name in SETS:
        u=t.loc[name]
        for variant in u.columns:
            x=(u.conserve-u[variant]).values*100
            a,b=np.quantile(np.random.default_rng(855).choice(x,(10000,len(x))).mean(1),[.025,.975])
            rows.append(dict(dataset=name,variant=variant,accuracy=u[variant].mean(),pp=x.mean(),low=a,high=b,
                             wins=(x>0).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(ROOT/'switch_summary.csv',index=False)
    return result

if __name__=='__main__':
    print(summarize_switch(run_switch()))
