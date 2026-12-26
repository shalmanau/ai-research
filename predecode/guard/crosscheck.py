from guard.online import Table,simulate
from guard.data import CACHE
from collections import Counter
import csv,struct,random
import numpy as np
def records(part):
    with open(CACHE/(part+'.bin'),'rb') as f:
        while True:
            x=f.read(20)
            if not x:return
            g,p,n,i=struct.unpack('<IIIQ',x)
            z=np.fromfile(f,'<i4',count=p+n).tolist()
            yield g,f'{i:x}',z[:p],z[p:]
def check(part,w,nq=160):
    m=Table(CACHE/'table.bin')
    ref={}
    with open(f'results/by-{part}{w}.csv') as f:
        for x in csv.DictReader(f):
            ref[x['id'],x['policy']]=tuple(int(x[k]) for k in ('calls','forced','prefix_excess'))
    qids=sorted(set(k for k,_ in ref))
    choose=set(random.Random(343951).sample(qids,min(nq,len(qids))))
    count=0;total=0
    for g,i,p,b in records(part):
        if i not in choose:continue
        total+=len(b)
        for arm in ('deep','bank','fused','always','safe','zero','reinvest','plus','safe_bank'):
            s=simulate(arm,p,b,m,width=w)
            if arm=='deep':e=s.ends
            if s.guarded:assert s.ref==e,(arm,i)
            pts=np.arange(1,len(b)+1)
            gap=max(0,max(np.searchsorted(s.ends,pts)-np.searchsorted(e,pts)))
            expected=ref[i,arm];got=(s.verified,s.forced,gap)
            assert expected==got,(i,arm,expected,got)
            count+=1
    print(part,w,len(choose),'prompts,',count,'paired rows, all virtual boundaries match,',total,'tokens')
if __name__=='__main__':
    import sys
    check(sys.argv[1],int(sys.argv[2]))
