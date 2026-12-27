"""Sharp decision stress under m-member replacement or total variation contamination."""
from __future__ import annotations

import numpy as np
from report import write_csv
from reader import EVENTS

with np.load("cache/check.npz",allow_pickle=False) as rec:
    data,meta=rec["endpoints"],rec["meta"]
a=(data[:,1]<10.2)&(data[:,2]>=10.2)
items=[]
for j,key in enumerate(["all",*EVENTS]):
    mask=np.ones(len(data),dtype=bool) if j==0 else meta[:,1]==j-1
    for scope,pick in [("all",mask),("A_ambiguous",mask&a)]:
        lo,hi=data[pick,3:5].T
        base=np.sum((lo>=10.2)|(hi<10.2))
        for d in (0,1,2):
            n_low=int(np.sum(hi+d<10.2))
            n_high=int(np.sum(lo-d>=10.2))
            invariant=n_low+n_high
            item=dict(event=key,scope=scope,radius=d,n=int(pick.sum()),low=n_low,high=n_high,
                      invariant=invariant,resolved=invariant/int(pick.sum()),retention=invariant/int(base))
            items.append(item)
            if scope=="A_ambiguous":print(item)
write_csv("dependence.csv",items)
