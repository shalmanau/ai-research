"""Descriptive activation diagnostics. No information is carried from the validation inputs into interventions."""
import numpy as np
from pathlib import Path
import csv
def moments(x,s):
    for i,y in enumerate(x):
        val=np.linalg.norm(y,axis=2)
        q=np.quantile(val,[0.,.05,.5,.95,1])
        main=y[:,4:]
        channel=main.mean((0,1))
        vc=main.var((0,1))
        order=np.argsort(-abs(channel))
        comp=float((channel**2).sum()/np.square(main).sum(2).mean())
        ex=sorted(np.argsort(-np.square(main).mean((0,1)))[:12].tolist())
        r=dict(source=s,step=i,sink0=float(val[:,0].mean()),others=float(val[:,4:].mean()),median=float(q[2]),maximum=float(q[4]),avg_norm=float(np.linalg.norm(channel)),ratio=comp)
        for j,k in enumerate(order[:12]):
            r['channel'+str(j)]=int(k)
            r['mean'+str(j)]=float(channel[k]);r['sd'+str(j)]=float(np.sqrt(vc[k]))
        print(s,i,np.round([*r.values()][2:8],3),order[:4].tolist(),np.round(channel[order[:4]],3).tolist(),flush=True)
        yield r
if __name__=='__main__':
    rows=[]
    for s in ['train','validation','noise','blank']:
        a=np.load(f'cache/native/path-llama-{s}-2-128-10-0.npy',mmap_mode='r')
        rows.extend(moments(a[:-1],s))
    with open('reports/native/clock-llama/moments.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
